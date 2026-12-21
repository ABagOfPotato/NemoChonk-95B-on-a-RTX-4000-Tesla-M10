#include "strata/core/remote_expert_opt.hpp"
#include "strata/core/remote_experts.hpp"
#include "strata/core/on_device.hpp"
#include "strata/kernels/cpu/expert_layout.hpp"
#include "strata/kernels/elementwise.hpp"
#include "strata/kernels/verify_kernels.hpp"
#include "strata/kernels/window_limits.hpp"

#include <algorithm>
#include <cstring>

namespace strata::core {
namespace {
constexpr int64_t H = strata::kernels::cpu::H;
constexpr int K = 10, MAXT = strata::kernels::kWindowMaxT, CAP = MAXT * K;   // (a window's rows)
struct ReduceMeta { int32_t row[CAP]; float weight[CAP]; };

bool check(cudaError_t status, std::string& err) {
    if (status == cudaSuccess) return true;
    err = std::string("remote expert decode optimization: ") + cudaGetErrorString(status);
    return false;
}

__global__ void reduce_experts(const float* parts, const ReduceMeta* meta, float* sum) {
    const int t = blockIdx.y, c = blockIdx.x * blockDim.x + threadIdx.x;
    if (c >= H) return;
    float v = 0.0f;
    for (int j = 0; j < K; ++j) {
        const int i = t * K + j, r = meta->row[i];
        if (r >= 0) v += parts[(int64_t) r * H + c] * meta->weight[i];
    }
    sum[(int64_t) t * H + c] = v;
}

// Like the upstream mapped-row copy, also skip rows returned in the remote sum.
__global__ void copy_cpu_rows(float4* dst, const volatile float4* src, const int32_t* mask,
                              const int32_t* hit_rows, const int32_t* count) {
    const int row = blockIdx.x;
    __shared__ int skip;
    if (threadIdx.x == 0) {
        int s = mask[row];
        for (int i = 0; i < *count; ++i) s |= hit_rows[i] == row;
        skip = s;
    }
    __syncthreads();
    const int64_t start = (int64_t) row * (H / 4);
    for (int i = threadIdx.x; i < H / 4; i += blockDim.x)
        dst[start + i] = skip ? make_float4(0, 0, 0, 0) : const_cast<const float4*>(src)[start + i];
}
} // namespace

void RemoteExpertOpt::attach(RemoteExperts& remote) {
    remote.remote_opt_ = this;
    peers_.push_back({&remote});
}

bool RemoteExpertOpt::init(std::string& err) {
    void* mapped = nullptr;
    if (!check(cudaHostAlloc((void**) &h_sum_, MAXT * (H + K) * sizeof(float),
                             cudaHostAllocPortable | cudaHostAllocMapped), err) ||
        !check(cudaHostGetDevicePointer(&mapped, h_sum_, 0), err)) return false;
    m_sum_ = (float*) mapped;
    h_mask_ = reinterpret_cast<int32_t*>(h_sum_ + MAXT * H);
    m_mask_ = reinterpret_cast<int32_t*>(m_sum_ + MAXT * H);
    for (auto& p : peers_) {
        const OnDevice on(p.remote->device_);
        if (!check(cudaMalloc((void**) &p.sum, MAXT * H * sizeof(float)), err)) return false;
    }
    return true;
}

RemoteExpertOpt::~RemoteExpertOpt() {
    for (auto& p : peers_) {
        const OnDevice on(p.remote->device_);
        if (p.remote->stream_) cudaStreamSynchronize(p.remote->stream_);
        if (p.sum) cudaFree(p.sum);
        p.remote->remote_opt_ = nullptr;
    }
    if (h_sum_) cudaFreeHost(h_sum_);
}

size_t RemoteExpertOpt::metadata_bytes() { return sizeof(ReduceMeta); }

void RemoteExpertOpt::begin(const float* weights, int token_begin, int tokens) {
    weights_ = weights;
    token_begin_ = token_begin;
    tokens_ = tokens;
    std::memset(h_sum_ + token_begin * H, 0, tokens * H * sizeof(float));
    std::memset(h_mask_ + token_begin * K, 0, tokens * K * sizeof(int32_t));
}

void RemoteExpertOpt::prepare(const RemoteExperts& remote, void* metadata) const {
    auto* m = (ReduceMeta*) metadata;
    std::fill(m->row, m->row + tokens_ * K, -1);
    for (size_t i = 0; i < remote.original_row_.size(); ++i)
        m->row[remote.original_row_[i]] = (int32_t) i;
    std::memcpy(m->weight, weights_, tokens_ * K * sizeof(float));
}

bool RemoteExpertOpt::reduce(RemoteExperts& remote, const void* metadata, std::string& err) {
    const auto& p = *std::find_if(peers_.begin(), peers_.end(), [&](const Peer& p) { return p.remote == &remote; });
    // finish() synchronizes this stream before the host reads h_out_. When mapped output is available,
    // write the reduced rows there directly, avoiding a separate device-to-host copy for every layer.
    float* sum = remote.zero_copy_ ? remote.z_out_ : p.sum;
    reduce_experts<<<dim3((H + 255) / 256, tokens_), 256, 0, remote.stream_>>>(
        remote.d_out_, (const ReduceMeta*) metadata, sum);
    if (remote.zero_copy_) return check(cudaGetLastError(), err);
    return check(cudaMemcpyAsync(remote.h_out_, p.sum, tokens_ * H * sizeof(float),
                                  cudaMemcpyDeviceToHost, remote.stream_), err);
}

void RemoteExpertOpt::accumulate(const RemoteExperts& remote) {
    for (int64_t i = 0; i < tokens_ * H; ++i) h_sum_[token_begin_ * H + i] += remote.h_out_[i];
    for (int i = 0; i < tokens_ * K; ++i)
        h_mask_[token_begin_ * K + i] |= remote.owned_[(size_t) i] != 0;
}

void RemoteExpertOpt::copy_rows(float* dst, const float* src, int token_begin, int tokens,
                         const int32_t* hit_rows, const int32_t* count, void* stream) const {
    copy_cpu_rows<<<tokens * K, 128, 0, (cudaStream_t) stream>>>(
        (float4*) dst, (const volatile float4*) src, m_mask_ + token_begin * K, hit_rows, count);
}

void RemoteExpertOpt::combine(float* dst, float* scratch, int token_begin, int tokens,
                       const uint32_t* skip, uint32_t ring, void* stream) const {
    const float* sum = m_sum_ + token_begin * H;
    if (skip) {
        // An all-primary device-planned group bypasses the host: ignore its stale sum.
        strata::kernels::copy_or_zero_from_mapped(scratch, sum, tokens * H, skip, ring, stream);
        sum = scratch;
    }
    strata::kernels::add_inplace(dst, sum, tokens * H, stream);
}

bool RemoteExpertOpt::owns(int64_t layer, int32_t expert) const {
    for (const auto& p : peers_)
        if (p.remote->cache_.slot_of(layer, expert) >= 0) return true;
    return false;
}

bool RemoteExpertOpt::adapt(const std::vector<float>& usage, const std::vector<int32_t>& primary,
                     const std::vector<std::pair<int32_t, int32_t>>& pending, int max_swaps,
                     ExpertSource& source) {
    if (max_swaps <= 0) return true;
    const auto& lay = strata::kernels::cpu::expert_layout();
    std::vector<uint8_t> resident(primary.size(), 0);
    for (size_t i = 0; i < primary.size(); ++i) resident[i] = primary[i] >= 0;
    for (const auto& [i, slot] : pending) resident[(size_t) i] = 1;
    for (const auto& p : peers_) {
        const auto& r = *p.remote;
        for (int32_t l = 0; l < (int32_t) r.layers_present_.size(); ++l)
            for (int32_t e = 0; e < r.n_expert_; ++e)
                if (r.cache_.slot_of(l, e) >= 0) resident[(size_t) l * r.n_expert_ + e] = 1;
    }
    struct Swap { float gain; int32_t layer, in, out; };
    std::string err;
    for (auto& p : peers_) {
        auto& r = *p.remote;
        std::vector<Swap> swaps;
        std::vector<std::pair<float, int32_t>> candidates, victims;
        for (int32_t l = 0; l < (int32_t) r.layers_present_.size(); ++l) {
            candidates.clear(); victims.clear();
            const size_t base = (size_t) l * r.n_expert_;
            float primary_cold = 1.0e30f;
            for (int32_t e = 0; e < r.n_expert_; ++e) {
                const float u = usage[base + e];
                if (primary[base + e] >= 0) primary_cold = std::min(primary_cold, u);
                if (r.cache_.slot_of(l, e) >= 0) victims.emplace_back(u, e);
                else if (!resident[base + e] && u >= 2.0f) candidates.emplace_back(u, e);
            }
            const size_t n = std::min(candidates.size(), victims.size());
            if (!n) continue;
            std::sort(candidates.begin(), candidates.end(), [](auto& a, auto& b) { return a.first > b.first; });
            std::partial_sort(victims.begin(), victims.begin() + n, victims.end(),
                              [](auto& a, auto& b) { return a.first < b.first; });
            for (size_t i = 0; i < n; ++i) {
                if (victims[i].first > primary_cold) break;
                if (candidates[i].first < victims[i].first + 1.5f) break;
                swaps.push_back({candidates[i].first - victims[i].first, l, candidates[i].second, victims[i].second});
            }
        }
        std::sort(swaps.begin(), swaps.end(), [](auto& a, auto& b) { return a.gain > b.gain; });
        if ((int) swaps.size() > max_swaps) swaps.resize((size_t) max_swaps);
        if (swaps.empty()) continue;
        const OnDevice on(r.device_);
        for (const auto& s : swaps) {
            const uint8_t* in_blob = source.blob(s.layer, s.in);
            if (!r.cache_.fill_slot(r.cache_.slot_of(s.layer, s.out), in_blob,
                                    r.stream_, err, (int64_t) lay.blob_bytes(s.layer))) return false;
            source.note_async_read(in_blob, r.stream_);   // #1237
        }
        if (!check(cudaStreamSynchronize(r.stream_), err)) return false;
        for (const auto& s : swaps) {
            r.cache_.replace(s.layer, s.out, s.in);
            const size_t base = (size_t) s.layer * r.n_expert_;
            resident[base + s.out] = 0;
            resident[base + s.in] = 1;
        }
    }
    return true;
}
} // namespace strata::core

// ---------------------------------------------------------------------------------------------------------------------------
// HomeAI patch 0006: STRATA_REMOTE_Q8P=1 - a helper-GPU expert kernel for Q8_0 gate/up/down experts (Qwen4-35B-A3B Q8: 2048 x 512),
// written for Tesla M10 / GM107 (sm_50) from two measurements:
//   experiments/strata-q8/m10bench/gm107_gemv.cu  one GM107 reads 75 GB/s; a warp-per-row int8 x int8 GEMV with 32-bit loads reaches 63 GB/s,
//                                                 while the generic path (34-byte GGUF blocks, 16-bit loads) ran a helper launch at ~25 GB/s
//   m10dis (github.com/crgregersen/m10dis)        one warp per output row, activations staged once per block in shared memory, warp-shuffle
//                                                 reductions, no block-wide reduction, no fast-math
// The slot holds the expert PLANAR (RemoteExperts::open re-lays the GGUF blob out on the host, same number of bytes):
//   [0, 1 MiB)        gate  int8 [512][2048]
//   [1 MiB, 2 MiB)    up    int8 [512][2048]
//   [2 MiB, 3 MiB)    down  TRANSPOSED: uint32 [128][2048] (word w of output row r), patch 0007
//   3 MiB             gate scales fp16 [512][64], then up scales fp16 [512][64], then down scales fp16 [16][2048] (transposed)
// The arithmetic is ggml's Q8_0 x Q8_1 integer chain (per 32 values: sum(int8 * int8) * d_weight * d_activation), SwiGLU, then
// ggml's quantize_row_q8_1 of the 512 intermediates, as native_expert_grouped does: the same values up to the float summation order.
#include <cuda_fp16.h>
#include <cmath>
#include <cstdint>
namespace strata::kernels {
namespace {
constexpr int Q8P_H = 2048, Q8P_FF = 512, Q8P_E = 4;   // Q8P_E: entries (tokens routed to one expert) per pass over its weights
// (patch 0010) a slot holds `ffs` of the 512 intermediate rows: 512 = the whole expert, 128 = a quarter (STRATA_REMOTE_Q8S=4: every expert is
// sliced over four helper GPUs, each computes its quarter of gate/up and the down contribution of those 128 intermediates, the host adds the four
// partial outputs: m10dis's "slice, do not place" - every die gets the same work for every layer, so no die is the one the layer waits for).
// Offsets inside a slot, as functions of ffs (512 gives the patch 0006 layout: 1 MiB, 2 MiB, 3 MiB, +64 KiB, +64 KiB):
#define Q8P_UP ((size_t) ffs * Q8P_H)
#define Q8P_DOWN ((size_t) ffs * Q8P_H * 2)
#define Q8P_SG ((size_t) ffs * Q8P_H * 3)
#define Q8P_SU (Q8P_SG + (size_t) ffs * (Q8P_H / 32) * 2)
#define Q8P_SD (Q8P_SU + (size_t) ffs * (Q8P_H / 32) * 2)

__device__ __forceinline__ float q8p_wsum(float v) {
    v += __shfl_down_sync(0xffffffffu, v, 16);
    v += __shfl_down_sync(0xffffffffu, v, 8);
    v += __shfl_down_sync(0xffffffffu, v, 4);
    v += __shfl_down_sync(0xffffffffu, v, 2);
    v += __shfl_down_sync(0xffffffffu, v, 1);
    return v;
}
__device__ __forceinline__ float q8p_wmax(float v) {
    v = fmaxf(v, __shfl_xor_sync(0xffffffffu, v, 16));
    v = fmaxf(v, __shfl_xor_sync(0xffffffffu, v, 8));
    v = fmaxf(v, __shfl_xor_sync(0xffffffffu, v, 4));
    v = fmaxf(v, __shfl_xor_sync(0xffffffffu, v, 2));
    v = fmaxf(v, __shfl_xor_sync(0xffffffffu, v, 1));
    return v;
}
__device__ __forceinline__ int q8p_dot4(uint32_t v, uint32_t u) {
    int t = (int) (int8_t) (v) * (int) (int8_t) (u);
    t += (int) (int8_t) (v >> 8) * (int) (int8_t) (u >> 8);
    t += (int) (int8_t) (v >> 16) * (int) (int8_t) (u >> 16);
    t += ((int32_t) v >> 24) * ((int32_t) u >> 24);
    return t;
}

// gate + up + SwiGLU + q8_1 of the intermediates (patch 0008: the second form of this kernel).  grid (16, groups), 256 threads: a block is 32
// intermediate rows of one expert (= one 32-value q8_1 block of h); a warp does 4 of them, TWO AT A TIME (four independent load chains), and the
// inner loop is compiled for 1, 2 or 4 entries so it carries no per-entry test.  q8p_bench on one GM107 (3 experts, 5 entries): 119.7 us against
// 142.2 us for the first form (one row at a time, a test per entry).
// (patch 0011) FFS, the slot's intermediate rows, is a template parameter: as a run-time argument (patch 0010) every row address cost a multiply
// and the whole-expert path lost ~8% (s3-07: 101.2 -> 93.6 tok/s).
template <int EC, int FFS>
__device__ __forceinline__ void q8p_gu_rows(const uint8_t* blob, int row0, int lane, int slot0, int c, const uint32_t (*xs)[Q8P_H / 4],
                                            const float (*xd)[Q8P_H / 32], float (*hb)[32]) {
    constexpr int ffs = FFS;
    for (int rr = 0; rr < 4; rr += 2) {
        float ag[2][EC], au[2][EC];
#pragma unroll
        for (int p = 0; p < 2; ++p)
#pragma unroll
            for (int e = 0; e < EC; ++e) { ag[p][e] = 0.0f; au[p][e] = 0.0f; }
        for (int j = lane; j < Q8P_H / 4; j += 32) {
#pragma unroll
            for (int p = 0; p < 2; ++p) {
                const int row = row0 + rr + p;
                const uint32_t wg = reinterpret_cast<const uint32_t*>(blob + (size_t) row * Q8P_H)[j];
                const uint32_t wu = reinterpret_cast<const uint32_t*>(blob + Q8P_UP + (size_t) row * Q8P_H)[j];
                const float sg = __half2float((reinterpret_cast<const __half*>(blob + Q8P_SG) + (size_t) row * (Q8P_H / 32))[j >> 3]);
                const float su = __half2float((reinterpret_cast<const __half*>(blob + Q8P_SU) + (size_t) row * (Q8P_H / 32))[j >> 3]);
#pragma unroll
                for (int e = 0; e < EC; ++e) {
                    const uint32_t u = xs[e][j];
                    const float d = xd[e][j >> 3];
                    ag[p][e] = fmaf((float) q8p_dot4(wg, u), sg * d, ag[p][e]);
                    au[p][e] = fmaf((float) q8p_dot4(wu, u), su * d, au[p][e]);
                }
            }
        }
#pragma unroll
        for (int p = 0; p < 2; ++p)
#pragma unroll
            for (int e = 0; e < EC; ++e) {
                const float a = q8p_wsum(ag[p][e]), b = q8p_wsum(au[p][e]);
                if (lane == 0 && e < c) hb[e][slot0 + rr + p] = a / (1.0f + expf(-a)) * b;
            }
    }
}

template <int FFS>
__global__ void __launch_bounds__(256) q8p_gu_kernel(const unsigned long long* __restrict__ grp_ptr, const int32_t* __restrict__ grp_start,
                                                    const int32_t* __restrict__ n_groups, const int32_t* __restrict__ ent_tok,
                                                    const uint8_t* __restrict__ xq, uint8_t* __restrict__ hq) {
    constexpr int ffs = FFS;
    const int g = blockIdx.y;
    if (g >= *n_groups) return;
    const int e0 = grp_start[g], cnt = grp_start[g + 1] - e0;
    const uint8_t* blob = reinterpret_cast<const uint8_t*>(grp_ptr[g]);
    __shared__ uint32_t xs[Q8P_E][Q8P_H / 4];
    __shared__ float xd[Q8P_E][Q8P_H / 32];
    __shared__ float hb[Q8P_E][32];
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
    for (int base = 0; base < cnt; base += Q8P_E) {
        const int c = min(Q8P_E, cnt - base);
        for (int i = threadIdx.x; i < Q8P_E * (Q8P_H / 4); i += 256) {
            const int e = i / (Q8P_H / 4), w = i % (Q8P_H / 4);
            uint32_t v = 0;   // (entries past c are zero: the 4-entry form reads them)
            if (e < c) {
                const uint8_t* blk = xq + ((size_t) ent_tok[e0 + base + e] * (Q8P_H / 32) + (w >> 3)) * 36;
                v = *reinterpret_cast<const uint32_t*>(blk + 4 + (w & 7) * 4);
            }
            xs[e][w] = v;
        }
        for (int i = threadIdx.x; i < Q8P_E * (Q8P_H / 32); i += 256) {
            const int e = i / (Q8P_H / 32), b = i % (Q8P_H / 32);
            xd[e][b] = e < c ? __half2float(*reinterpret_cast<const __half*>(xq + ((size_t) ent_tok[e0 + base + e] * (Q8P_H / 32) + b) * 36)) : 0.0f;
        }
        __syncthreads();
        const int row0 = blockIdx.x * 32 + warp * 4;
        if (c == 1) q8p_gu_rows<1, FFS>(blob, row0, lane, warp * 4, c, xs, xd, hb);
        else if (c == 2) q8p_gu_rows<2, FFS>(blob, row0, lane, warp * 4, c, xs, xd, hb);
        else q8p_gu_rows<4, FFS>(blob, row0, lane, warp * 4, c, xs, xd, hb);
        __syncthreads();
        if (warp < c) {   // warp e quantizes entry e's 32 intermediates of this block: ggml quantize_row_q8_1
            const float v = hb[warp][lane];
            const float amax = q8p_wmax(fabsf(v));
            const float d = amax / 127.0f;
            const float id = d != 0.0f ? 1.0f / d : 0.0f;
            const int q = (int) roundf(v * id);
            float sum = q8p_wsum((float) q);
            uint8_t* blk = hq + ((size_t) (e0 + base + warp) * (ffs / 32) + blockIdx.x) * 36;
            blk[4 + lane] = (uint8_t) (int8_t) q;
            if (lane == 0) {
                reinterpret_cast<__half*>(blk)[0] = __float2half(d);
                reinterpret_cast<__half*>(blk)[1] = __float2half(d * sum);
            }
        }
        __syncthreads();
    }
}

// down, TRANSPOSED (patch 0007; m10dis's down layout): one thread per output row; the slot stores the down weights as [input word][row]
// (a word = 4 consecutive inputs of one output row) and the scales as [input block][row], so a warp's loads are contiguous and no shuffle is
// needed; the int8 products of a 32-input block are summed as an integer, one FMA per block.  grid (8, groups), 256 threads.
// q8p_bench on one GM107 (3 experts, 5 entries): 74.5 us against 127.5 us for the warp-per-row kernel it replaces.
template <int FFS>
__global__ void __launch_bounds__(256) q8p_down_kernel(const unsigned long long* __restrict__ grp_ptr, const int32_t* __restrict__ grp_start,
                                                      const int32_t* __restrict__ n_groups, const int32_t* __restrict__ ent_dst,
                                                      const uint8_t* __restrict__ hq, float* __restrict__ out) {
    constexpr int ffs = FFS;
    const int g = blockIdx.y;
    if (g >= *n_groups) return;
    const int e0 = grp_start[g], cnt = grp_start[g + 1] - e0;
    const uint8_t* blob = reinterpret_cast<const uint8_t*>(grp_ptr[g]);
    const uint32_t* DT = reinterpret_cast<const uint32_t*>(blob + Q8P_DOWN);   // [128][2048]
    const __half* SDT = reinterpret_cast<const __half*>(blob + Q8P_SD);        // [16][2048]
    __shared__ uint32_t hs[Q8P_E][Q8P_FF / 4];
    __shared__ float hd[Q8P_E][Q8P_FF / 32];
    const int row = blockIdx.x * 256 + threadIdx.x;
    for (int base = 0; base < cnt; base += Q8P_E) {
        const int c = min(Q8P_E, cnt - base);
        for (int i = threadIdx.x; i < c * (ffs / 4); i += 256) {
            const int e = i / (ffs / 4), w = i % (ffs / 4);
            const uint8_t* blk = hq + ((size_t) (e0 + base + e) * (ffs / 32) + (w >> 3)) * 36;
            hs[e][w] = *reinterpret_cast<const uint32_t*>(blk + 4 + (w & 7) * 4);
        }
        if (threadIdx.x < c * (ffs / 32)) {
            const int e = threadIdx.x / (ffs / 32), b = threadIdx.x % (ffs / 32);
            hd[e][b] = __half2float(*reinterpret_cast<const __half*>(hq + ((size_t) (e0 + base + e) * (ffs / 32) + b) * 36));
        }
        __syncthreads();
        float acc[Q8P_E];
#pragma unroll
        for (int e = 0; e < Q8P_E; ++e) acc[e] = 0.0f;
        for (int b = 0; b < ffs / 32; ++b) {
            int t[Q8P_E];
#pragma unroll
            for (int e = 0; e < Q8P_E; ++e) t[e] = 0;
#pragma unroll
            for (int k = 0; k < 8; ++k) {
                const uint32_t w = DT[(size_t) (b * 8 + k) * Q8P_H + row];
#pragma unroll
                for (int e = 0; e < Q8P_E; ++e)
                    if (e < c) t[e] += q8p_dot4(w, hs[e][b * 8 + k]);
            }
            const float sd = __half2float(SDT[(size_t) b * Q8P_H + row]);
#pragma unroll
            for (int e = 0; e < Q8P_E; ++e)
                if (e < c) acc[e] = fmaf((float) t[e], sd * hd[e][b], acc[e]);
        }
#pragma unroll
        for (int e = 0; e < Q8P_E; ++e)
            if (e < c) out[(size_t) ent_dst[e0 + base + e] * Q8P_H + row] = acc[e];
        __syncthreads();
    }
}
}  // namespace

void q8p_expert_grouped(const unsigned long long* grp_ptr, const int32_t* grp_start, const int32_t* n_groups, const int32_t* ent_dst, const int32_t* ent_tok,
                        int groups, const void* x_q8_1, void* scratch, float* out, void* stream, int ffs) {
    if (groups <= 0) return;
    cudaStream_t s = (cudaStream_t) stream;
    const auto* xq = static_cast<const uint8_t*>(x_q8_1);
    auto* hq = static_cast<uint8_t*>(scratch);
    const dim3 gg((unsigned) (ffs / 32), (unsigned) groups), gd(Q8P_H / 256, (unsigned) groups);
#define Q8P_LAUNCH(F) q8p_gu_kernel<F><<<gg, 256, 0, s>>>(grp_ptr, grp_start, n_groups, ent_tok, xq, hq); q8p_down_kernel<F><<<gd, 256, 0, s>>>(grp_ptr, grp_start, n_groups, ent_dst, hq, out)
    if (ffs == 512) { Q8P_LAUNCH(512); }
    else if (ffs == 256) { Q8P_LAUNCH(256); }
    else if (ffs == 64) { Q8P_LAUNCH(64); }   // patch 0013: eight slices (two M10 cards)
    else { Q8P_LAUNCH(128); }
#undef Q8P_LAUNCH
}

// The host side of the layout: one GGUF expert blob (Q8_0 rows: gate, up, down; a block is fp16 d + 32 int8) -> the planar slot above, or
// (patch 0010) slice `slice` of `nslices` of it: intermediate rows [slice * ffs, (slice + 1) * ffs) of gate and up, and the down weights of those inputs.
void q8p_relayout(const uint8_t* blob, size_t up_off, size_t down_off, uint8_t* dst, int slice, int nslices) {
    const int ffs = Q8P_FF / nslices, r0 = slice * ffs;
    auto rows = [&](const uint8_t* src, uint8_t* q, uint8_t* d) {   // ffs rows of 2048 from row r0
        const int nb = Q8P_H / 32;
        for (int r = 0; r < ffs; ++r)
            for (int b = 0; b < nb; ++b) {
                const uint8_t* blk = src + ((size_t) (r0 + r) * nb + b) * 34;
                std::memcpy(d + ((size_t) r * nb + b) * 2, blk, 2);
                std::memcpy(q + (size_t) r * Q8P_H + (size_t) b * 32, blk + 2, 32);
            }
    };
    rows(blob, dst, dst + Q8P_SG);
    rows(blob + up_off, dst + Q8P_UP, dst + Q8P_SU);
    // down, transposed: word w of output row r at [w][r], block scale b of row r at [b][r], for the slice's input blocks only
    const int b0 = r0 / 32, nbs = ffs / 32;
    for (int r = 0; r < Q8P_H; ++r)
        for (int b = 0; b < nbs; ++b) {
            const uint8_t* blk = blob + down_off + ((size_t) r * (Q8P_FF / 32) + (b0 + b)) * 34;
            std::memcpy(dst + Q8P_SD + ((size_t) b * Q8P_H + r) * 2, blk, 2);
            for (int k = 0; k < 8; ++k) std::memcpy(dst + Q8P_DOWN + ((size_t) (b * 8 + k) * Q8P_H + r) * 4, blk + 2 + k * 4, 4);
        }
}
size_t q8p_slot_bytes(int nslices) { const int ffs = Q8P_FF / nslices; return Q8P_SD + (size_t) (ffs / 32) * Q8P_H * 2; }
}  // namespace strata::kernels

// ---------------------------------------------------------------------------------------------------------------------------
// HomeAI patch 0015: a helper's planar / sliced slot back to GGUF bytes, on the die - so the helpers can be the SOURCE of expert weights for
// prompt reading (STRATA_PREFILL_HELPER_SOURCE) with the planar kernel's layout too: a machine whose RAM cannot hold the experts.
// One thread per 34-byte Q8_0 block (fp16 d + 32 int8).  Output per slot, back to back: the slice's gate rows (ffs x 2176 bytes, GGUF order),
// its up rows, then for every down row its (ffs / 32) blocks; the host puts the three pieces at their places in the blob image.
namespace strata::kernels {
namespace {
template <int FFS>
__global__ void __launch_bounds__(256) q8p_unlayout_kernel(const unsigned long long* __restrict__ slot_ptr, uint8_t* __restrict__ out) {
    constexpr int ffs = FFS;
    constexpr int NBG = Q8P_H / 32, NBD = FFS / 32;                    // blocks per gate/up row, per down row (of this slice)
    constexpr int kGate = FFS * NBG, kAll = 2 * kGate + Q8P_H * NBD;   // blocks of gate, of the whole slice
    const int b = blockIdx.x * 256 + threadIdx.x;
    if (b >= kAll) return;
    const uint8_t* blob = reinterpret_cast<const uint8_t*>(slot_ptr[blockIdx.y]);
    uint8_t* o = out + (size_t) blockIdx.y * ((size_t) kAll * 34);
    uint32_t w[8];
    uint16_t d;
    if (b < 2 * kGate) {
        const bool up = b >= kGate;
        const int i = up ? b - kGate : b, row = i / NBG, blk = i % NBG;
        const uint32_t* q = reinterpret_cast<const uint32_t*>(blob + (up ? Q8P_UP : 0) + (size_t) row * Q8P_H) + blk * 8;
        d = *(reinterpret_cast<const uint16_t*>(blob + (up ? Q8P_SU : Q8P_SG)) + (size_t) row * NBG + blk);
#pragma unroll
        for (int k = 0; k < 8; ++k) w[k] = q[k];
    } else {
        const int i = b - 2 * kGate, row = i / NBD, blk = i % NBD;
        const uint32_t* dt = reinterpret_cast<const uint32_t*>(blob + Q8P_DOWN);
        d = *(reinterpret_cast<const uint16_t*>(blob + Q8P_SD) + (size_t) blk * Q8P_H + row);
#pragma unroll
        for (int k = 0; k < 8; ++k) w[k] = dt[(size_t) (blk * 8 + k) * Q8P_H + row];
    }
    uint16_t* p = reinterpret_cast<uint16_t*>(o + (size_t) b * 34);   // 34 * b is even: 2-byte stores
    p[0] = d;
#pragma unroll
    for (int k = 0; k < 8; ++k) { p[1 + 2 * k] = (uint16_t) w[k]; p[2 + 2 * k] = (uint16_t) (w[k] >> 16); }
}
}  // namespace

/// `n` slots (device pointers in slot_ptr, a device array) -> out, n x q8p_slot_bytes(512 / ffs) bytes (the same size as a slot).
void q8p_unlayout(const unsigned long long* slot_ptr, int n, uint8_t* out, void* stream, int ffs) {
    if (n <= 0) return;
    cudaStream_t s = (cudaStream_t) stream;
    const unsigned gx = (unsigned) ((2 * ffs * (Q8P_H / 32) + Q8P_H * (ffs / 32) + 255) / 256);
    if (ffs == 512) q8p_unlayout_kernel<512><<<dim3(gx, (unsigned) n), 256, 0, s>>>(slot_ptr, out);
    else if (ffs == 256) q8p_unlayout_kernel<256><<<dim3(gx, (unsigned) n), 256, 0, s>>>(slot_ptr, out);
    else if (ffs == 64) q8p_unlayout_kernel<64><<<dim3(gx, (unsigned) n), 256, 0, s>>>(slot_ptr, out);
    else q8p_unlayout_kernel<128><<<dim3(gx, (unsigned) n), 256, 0, s>>>(slot_ptr, out);
}
}  // namespace strata::kernels

// HomeAI patch 0016: STRATA_REMOTE_KEEPWARM=<iterations> - one tiny busy kernel per helper launch on a second, low-priority stream, so a die that
// only works ~0.3 ms of every ~0.7 ms layer still looks busy to the driver and keeps its top clock level (the dies sit at 1032 MHz in decode and
// reach 1150 MHz under sustained load).  One block of 32 threads: a fraction of one of the five SMs.
namespace strata::kernels {
namespace {
__global__ void q8p_spin_kernel(int iters, unsigned* sink) {
    unsigned v = threadIdx.x + 1;
    for (int i = 0; i < iters; ++i) v = v * 1664525u + 1013904223u;
    if (threadIdx.x == 0) *sink = v;
}
}  // namespace
void q8p_spin(int iters, unsigned* sink, void* stream) { q8p_spin_kernel<<<1, 32, 0, (cudaStream_t) stream>>>(iters, sink); }
}  // namespace strata::kernels

// ---------------------------------------------------------------------------------------------------------------------------
// HomeAI patch 0017: the planar helper-GPU expert kernel (patch 0006-0011) for K-quant experts - Q6_K (ggml type 14) and Q4_K (type 12),
// gate/up/down of one type, Qwen4-35B-A3B's 2048 x 512.  Same shape as the Q8 kernel (a warp per gate/up row, two rows at a time; down
// transposed, a thread per output row; q8_1 activations; slices of 512 / N intermediate rows), but the weights stay PACKED on the die:
// the M10 kernels are memory-bound (FINDINGS: 75 GB/s read, clocks do not help), so the bytes per weight are the lever.
//
// Values (ggml): Q6_K  w = d * sc[i / 16] * (q6 - 32)            q6 in 0..63, sc int8, d fp16 per 256
//                Q4_K  w = d * sc[i / 32] * q4 - dmin * m[i / 32] q4 in 0..15, sc and m 6-bit, d and dmin fp16 per 256
// With a q8_1 activation block (32 values x, scale dx):  sum(w * x * dx) is computed in integers per sub-block:
//                Q6_K  dx * d * sc * (sum(q6 * x) - 32 * sum16(x))
//                Q4_K  dx * (d * sc * sum(q4 * x) - dmin * m * sum32(x))
// The slot (offsets: kq_layout below; ffs = the slot's intermediate rows):
//   gate, up     L: uint32 [ffs][256]      nibble k of word j = the low 4 bits of input 8j + k
//                H: uint32 [ffs][128]      (Q6_K) bits 2k of word i = the high 2 bits of input 16i + k
//                S: int8 [ffs][128] (Q6_K: per 16 inputs) or uint8 [ffs][64] (Q4_K: per 32 inputs);  M: uint8 [ffs][64] (Q4_K mins)
//                D: fp16 [ffs][8] (Q6_K: d per 256 inputs) or fp16 [ffs][16] (Q4_K: d[8], then dmin[8])
//   down         TRANSPOSED, as in patch 0007:  L uint32 [ffs/8][2048], H uint32 [ffs/16][2048] (Q6_K), S [ffs/16 or ffs/32][2048],
//                M uint8 [ffs/32][2048] (Q4_K), D fp16 [nsb][2048] (Q6_K) or fp16 pairs {d, dmin} [nsb][2048] (Q4_K); nsb = superblocks in the slice
#include <cuda_fp16.h>
#include <cmath>
#include <cstdint>
#include <cstring>
namespace strata::kernels {
namespace {
constexpr int KQ_H = 2048, KQ_FF = 512, KQ_E = 4;

struct KqLayout {
    size_t GL, UL, GH, UH, GS, US, GM, UM, GD, UD, DL, DH, DS, DM, DD, bytes;
    int srow, drow, nsb, dsub;   // S bytes per gate/up row, D bytes per gate/up row, down superblocks, inputs per down sub-block
};
__host__ __device__ constexpr KqLayout kq_layout(int kq, int ffs) {
    KqLayout L{};
    const size_t f = (size_t) ffs;
    const bool k6 = kq == 6;
    L.srow = k6 ? 128 : 64;
    L.drow = k6 ? 16 : 32;
    L.nsb = ffs >= 256 ? ffs / 256 : 1;
    L.dsub = k6 ? 16 : 32;
    L.GL = 0;
    L.UL = f * 1024;
    L.GH = 2 * f * 1024;
    L.UH = L.GH + (k6 ? f * 512 : 0);
    L.GS = L.UH + (k6 ? f * 512 : 0);
    L.US = L.GS + f * L.srow;
    L.GM = L.US + f * L.srow;
    L.UM = L.GM + (k6 ? 0 : f * 64);
    L.GD = L.UM + (k6 ? 0 : f * 64);
    L.UD = L.GD + f * L.drow;
    L.DL = L.UD + f * L.drow;
    L.DH = L.DL + f * 1024;
    L.DS = L.DH + (k6 ? f * 512 : 0);
    L.DM = L.DS + (f / L.dsub) * KQ_H;
    L.DD = L.DM + (k6 ? 0 : (f / 32) * KQ_H);
    L.bytes = L.DD + (size_t) L.nsb * KQ_H * (k6 ? 2 : 4);
    return L;
}

__device__ __forceinline__ float kq_wsum(float v) {
    v += __shfl_down_sync(0xffffffffu, v, 16);
    v += __shfl_down_sync(0xffffffffu, v, 8);
    v += __shfl_down_sync(0xffffffffu, v, 4);
    v += __shfl_down_sync(0xffffffffu, v, 2);
    v += __shfl_down_sync(0xffffffffu, v, 1);
    return v;
}
__device__ __forceinline__ float kq_wmax(float v) {
    v = fmaxf(v, __shfl_xor_sync(0xffffffffu, v, 16));
    v = fmaxf(v, __shfl_xor_sync(0xffffffffu, v, 8));
    v = fmaxf(v, __shfl_xor_sync(0xffffffffu, v, 4));
    v = fmaxf(v, __shfl_xor_sync(0xffffffffu, v, 2));
    v = fmaxf(v, __shfl_xor_sync(0xffffffffu, v, 1));
    return v;
}
__device__ __forceinline__ int kq_bsum4(uint32_t u) {
    return (int) (int8_t) u + (int) (int8_t) (u >> 8) + (int) (int8_t) (u >> 16) + ((int32_t) u >> 24);
}
// 8 unsigned 4-bit weights (nibbles of w) x 8 int8 activations (u0, u1)
__device__ __forceinline__ int kq_dot8_4(uint32_t w, uint32_t u0, uint32_t u1) {
    int t = (int) (w & 15u) * (int) (int8_t) u0;
    t += (int) ((w >> 4) & 15u) * (int) (int8_t) (u0 >> 8);
    t += (int) ((w >> 8) & 15u) * (int) (int8_t) (u0 >> 16);
    t += (int) ((w >> 12) & 15u) * ((int32_t) u0 >> 24);
    t += (int) ((w >> 16) & 15u) * (int) (int8_t) u1;
    t += (int) ((w >> 20) & 15u) * (int) (int8_t) (u1 >> 8);
    t += (int) ((w >> 24) & 15u) * (int) (int8_t) (u1 >> 16);
    t += (int) (w >> 28) * ((int32_t) u1 >> 24);
    return t;
}
// 8 unsigned 6-bit weights (low nibbles in w, high 2 bits in the low 16 bits of h) x 8 int8 activations
__device__ __forceinline__ int kq_dot8_6(uint32_t w, uint32_t h, uint32_t u0, uint32_t u1) {
    int t = (int) ((w & 15u) | ((h & 3u) << 4)) * (int) (int8_t) u0;
    t += (int) (((w >> 4) & 15u) | (((h >> 2) & 3u) << 4)) * (int) (int8_t) (u0 >> 8);
    t += (int) (((w >> 8) & 15u) | (((h >> 4) & 3u) << 4)) * (int) (int8_t) (u0 >> 16);
    t += (int) (((w >> 12) & 15u) | (((h >> 6) & 3u) << 4)) * ((int32_t) u0 >> 24);
    t += (int) (((w >> 16) & 15u) | (((h >> 8) & 3u) << 4)) * (int) (int8_t) u1;
    t += (int) (((w >> 20) & 15u) | (((h >> 10) & 3u) << 4)) * (int) (int8_t) (u1 >> 8);
    t += (int) (((w >> 24) & 15u) | (((h >> 12) & 3u) << 4)) * (int) (int8_t) (u1 >> 16);
    t += (int) ((w >> 28) | (((h >> 14) & 3u) << 4)) * ((int32_t) u1 >> 24);
    return t;
}

// gate + up for 4 rows of one warp, two at a time (the Q8 kernel's second form, patch 0008), EC entries
template <int KQ, int EC, int FFS>
__device__ __forceinline__ void kq_gu_rows(const uint8_t* blob, int row0, int lane, int slot0, int c, const uint32_t (*xs)[KQ_H / 4],
                                           const float (*xd)[KQ_H / 32], const int (*xb)[KQ_H / 16], float (*hb)[32]) {
    constexpr KqLayout L = kq_layout(KQ, FFS);
    for (int rr = 0; rr < 4; rr += 2) {
        float ag[2][EC], au[2][EC];
#pragma unroll
        for (int p = 0; p < 2; ++p)
#pragma unroll
            for (int e = 0; e < EC; ++e) { ag[p][e] = 0.0f; au[p][e] = 0.0f; }
        for (int k = 0; k < 8; ++k) {   // superblock k of the row: this lane's word is j (inputs 8j .. 8j + 7)
            const int j = lane + 32 * k;
#pragma unroll
            for (int p = 0; p < 2; ++p) {
                const size_t row = (size_t) (row0 + rr + p);
                const uint32_t wg = reinterpret_cast<const uint32_t*>(blob + L.GL + row * 1024)[j];
                const uint32_t wu = reinterpret_cast<const uint32_t*>(blob + L.UL + row * 1024)[j];
                const float dg = __half2float(reinterpret_cast<const __half*>(blob + L.GD + row * L.drow)[k]);
                const float du = __half2float(reinterpret_cast<const __half*>(blob + L.UD + row * L.drow)[k]);
                if (KQ == 6) {
                    const uint32_t hg = reinterpret_cast<const uint32_t*>(blob + L.GH + row * 512)[j >> 1] >> ((j & 1) * 16);
                    const uint32_t hu = reinterpret_cast<const uint32_t*>(blob + L.UH + row * 512)[j >> 1] >> ((j & 1) * 16);
                    const int sg = (int) (int8_t) (blob + L.GS + row * 128)[j >> 1];
                    const int su = (int) (int8_t) (blob + L.US + row * 128)[j >> 1];
#pragma unroll
                    for (int e = 0; e < EC; ++e) {
                        const uint32_t u0 = xs[e][2 * j], u1 = xs[e][2 * j + 1];
                        const float d = xd[e][j >> 2];
                        ag[p][e] = fmaf((float) (kq_dot8_6(wg, hg, u0, u1) * sg), dg * d, ag[p][e]);
                        au[p][e] = fmaf((float) (kq_dot8_6(wu, hu, u0, u1) * su), du * d, au[p][e]);
                    }
                } else {
                    const int sg = (int) (blob + L.GS + row * 64)[j >> 2];
                    const int su = (int) (blob + L.US + row * 64)[j >> 2];
#pragma unroll
                    for (int e = 0; e < EC; ++e) {
                        const uint32_t u0 = xs[e][2 * j], u1 = xs[e][2 * j + 1];
                        const float d = xd[e][j >> 2];
                        ag[p][e] = fmaf((float) (kq_dot8_4(wg, u0, u1) * sg), dg * d, ag[p][e]);
                        au[p][e] = fmaf((float) (kq_dot8_4(wu, u0, u1) * su), du * d, au[p][e]);
                    }
                }
            }
        }
        // the offset terms: Q6_K -32 * sum16(x) per 16-input sub-block (128 a row), Q4_K -dmin * m * sum32(x) per 32-input block (64 a row)
        if (KQ == 6) {
            for (int i = 0; i < 4; ++i) {
                const int s = lane + 32 * i;
#pragma unroll
                for (int p = 0; p < 2; ++p) {
                    const size_t row = (size_t) (row0 + rr + p);
                    const int sg = (int) (int8_t) (blob + L.GS + row * 128)[s];
                    const int su = (int) (int8_t) (blob + L.US + row * 128)[s];
                    const float dg = __half2float(reinterpret_cast<const __half*>(blob + L.GD + row * L.drow)[s >> 4]);
                    const float du = __half2float(reinterpret_cast<const __half*>(blob + L.UD + row * L.drow)[s >> 4]);
#pragma unroll
                    for (int e = 0; e < EC; ++e) {
                        const float d = xd[e][s >> 1];
                        const int b32 = 32 * xb[e][s];
                        ag[p][e] = fmaf(-(float) (b32 * sg), dg * d, ag[p][e]);
                        au[p][e] = fmaf(-(float) (b32 * su), du * d, au[p][e]);
                    }
                }
            }
        } else {
            for (int i = 0; i < 2; ++i) {
                const int b = lane + 32 * i;
#pragma unroll
                for (int p = 0; p < 2; ++p) {
                    const size_t row = (size_t) (row0 + rr + p);
                    const int mg = (int) (blob + L.GM + row * 64)[b];
                    const int mu = (int) (blob + L.UM + row * 64)[b];
                    const float dg = __half2float(reinterpret_cast<const __half*>(blob + L.GD + row * L.drow)[8 + (b >> 3)]);
                    const float du = __half2float(reinterpret_cast<const __half*>(blob + L.UD + row * L.drow)[8 + (b >> 3)]);
#pragma unroll
                    for (int e = 0; e < EC; ++e) {
                        const float d = xd[e][b];
                        const int bs = xb[e][b];
                        ag[p][e] = fmaf(-(float) (bs * mg), dg * d, ag[p][e]);
                        au[p][e] = fmaf(-(float) (bs * mu), du * d, au[p][e]);
                    }
                }
            }
        }
#pragma unroll
        for (int p = 0; p < 2; ++p)
#pragma unroll
            for (int e = 0; e < EC; ++e) {
                const float a = kq_wsum(ag[p][e]), b = kq_wsum(au[p][e]);
                if (lane == 0 && e < c) hb[e][slot0 + rr + p] = a / (1.0f + expf(-a)) * b;
            }
    }
}

// grid (ffs / 32, groups), 256 threads: a block is 32 intermediate rows of one expert (one q8_1 block of h); a warp does 4 of them
template <int KQ, int FFS>
__global__ void __launch_bounds__(256) kq_gu_kernel(const unsigned long long* __restrict__ grp_ptr, const int32_t* __restrict__ grp_start,
                                                   const int32_t* __restrict__ n_groups, const int32_t* __restrict__ ent_tok,
                                                   const uint8_t* __restrict__ xq, uint8_t* __restrict__ hq) {
    constexpr int ffs = FFS;
    constexpr int NB = KQ == 6 ? KQ_H / 16 : KQ_H / 32, WPB = KQ == 6 ? 4 : 8;   // activation sums: sub-blocks a row, words a sub-block
    const int g = blockIdx.y;
    if (g >= *n_groups) return;
    const int e0 = grp_start[g], cnt = grp_start[g + 1] - e0;
    const uint8_t* blob = reinterpret_cast<const uint8_t*>(grp_ptr[g]);
    __shared__ uint32_t xs[KQ_E][KQ_H / 4];
    __shared__ float xd[KQ_E][KQ_H / 32];
    __shared__ int xb[KQ_E][KQ_H / 16];
    __shared__ float hb[KQ_E][32];
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
    for (int base = 0; base < cnt; base += KQ_E) {
        const int c = min(KQ_E, cnt - base);
        for (int i = threadIdx.x; i < KQ_E * (KQ_H / 4); i += 256) {
            const int e = i / (KQ_H / 4), w = i % (KQ_H / 4);
            uint32_t v = 0;   // (entries past c are zero: the 4-entry form reads them)
            if (e < c) {
                const uint8_t* blk = xq + ((size_t) ent_tok[e0 + base + e] * (KQ_H / 32) + (w >> 3)) * 36;
                v = *reinterpret_cast<const uint32_t*>(blk + 4 + (w & 7) * 4);
            }
            xs[e][w] = v;
        }
        for (int i = threadIdx.x; i < KQ_E * (KQ_H / 32); i += 256) {
            const int e = i / (KQ_H / 32), b = i % (KQ_H / 32);
            xd[e][b] = e < c ? __half2float(*reinterpret_cast<const __half*>(xq + ((size_t) ent_tok[e0 + base + e] * (KQ_H / 32) + b) * 36)) : 0.0f;
        }
        __syncthreads();
        for (int i = threadIdx.x; i < KQ_E * NB; i += 256) {
            const int e = i / NB, b = i % NB;
            int sum = 0;
#pragma unroll
            for (int w = 0; w < WPB; ++w) sum += kq_bsum4(xs[e][b * WPB + w]);
            xb[e][b] = sum;
        }
        __syncthreads();
        const int row0 = blockIdx.x * 32 + warp * 4;
        if (c == 1) kq_gu_rows<KQ, 1, FFS>(blob, row0, lane, warp * 4, c, xs, xd, xb, hb);
        else if (c == 2) kq_gu_rows<KQ, 2, FFS>(blob, row0, lane, warp * 4, c, xs, xd, xb, hb);
        else kq_gu_rows<KQ, 4, FFS>(blob, row0, lane, warp * 4, c, xs, xd, xb, hb);
        __syncthreads();
        if (warp < c) {   // warp e quantizes entry e's 32 intermediates of this block: ggml quantize_row_q8_1
            const float v = hb[warp][lane];
            const float amax = kq_wmax(fabsf(v));
            const float d = amax / 127.0f;
            const float id = d != 0.0f ? 1.0f / d : 0.0f;
            const int q = (int) roundf(v * id);
            float sum = kq_wsum((float) q);
            uint8_t* blk = hq + ((size_t) (e0 + base + warp) * (ffs / 32) + blockIdx.x) * 36;
            blk[4 + lane] = (uint8_t) (int8_t) q;
            if (lane == 0) {
                reinterpret_cast<__half*>(blk)[0] = __float2half(d);
                reinterpret_cast<__half*>(blk)[1] = __float2half(d * sum);
            }
        }
        __syncthreads();
    }
}

// down, transposed: one thread per output row.  grid (8, groups), 256 threads.
template <int KQ, int FFS>
__global__ void __launch_bounds__(256) kq_down_kernel(const unsigned long long* __restrict__ grp_ptr, const int32_t* __restrict__ grp_start,
                                                     const int32_t* __restrict__ n_groups, const int32_t* __restrict__ ent_dst,
                                                     const uint8_t* __restrict__ hq, float* __restrict__ out) {
    constexpr int ffs = FFS;
    constexpr KqLayout L = kq_layout(KQ, FFS);
    constexpr int SUB = KQ == 6 ? 16 : 32, NS = FFS / SUB, WPS = SUB / 4;   // inputs per sub-block, sub-blocks, activation words per sub-block
    const int g = blockIdx.y;
    if (g >= *n_groups) return;
    const int e0 = grp_start[g], cnt = grp_start[g + 1] - e0;
    const uint8_t* blob = reinterpret_cast<const uint8_t*>(grp_ptr[g]);
    const uint32_t* DLp = reinterpret_cast<const uint32_t*>(blob + L.DL);   // [ffs / 8][2048]
    const uint32_t* DHp = reinterpret_cast<const uint32_t*>(blob + L.DH);   // [ffs / 16][2048] (Q6_K)
    const uint8_t* DSp = blob + L.DS;                                       // [NS][2048]
    const uint8_t* DMp = blob + L.DM;                                       // [ffs / 32][2048] (Q4_K)
    const __half* DDp = reinterpret_cast<const __half*>(blob + L.DD);
    __shared__ uint32_t hs[KQ_E][KQ_FF / 4];
    __shared__ float hd[KQ_E][KQ_FF / 32];
    __shared__ int hbs[KQ_E][KQ_FF / 16];
    const int row = blockIdx.x * 256 + threadIdx.x;
    for (int base = 0; base < cnt; base += KQ_E) {
        const int c = min(KQ_E, cnt - base);
        for (int i = threadIdx.x; i < c * (ffs / 4); i += 256) {
            const int e = i / (ffs / 4), w = i % (ffs / 4);
            const uint8_t* blk = hq + ((size_t) (e0 + base + e) * (ffs / 32) + (w >> 3)) * 36;
            hs[e][w] = *reinterpret_cast<const uint32_t*>(blk + 4 + (w & 7) * 4);
        }
        if (threadIdx.x < c * (ffs / 32)) {
            const int e = threadIdx.x / (ffs / 32), b = threadIdx.x % (ffs / 32);
            hd[e][b] = __half2float(*reinterpret_cast<const __half*>(hq + ((size_t) (e0 + base + e) * (ffs / 32) + b) * 36));
        }
        __syncthreads();
        if (threadIdx.x < c * NS) {
            const int e = threadIdx.x / NS, sb = threadIdx.x % NS;
            int sum = 0;
#pragma unroll
            for (int w = 0; w < WPS; ++w) sum += kq_bsum4(hs[e][sb * WPS + w]);
            hbs[e][sb] = sum;
        }
        __syncthreads();
        float acc[KQ_E];
#pragma unroll
        for (int e = 0; e < KQ_E; ++e) acc[e] = 0.0f;
        for (int b = 0; b < ffs / 32; ++b) {
            const int sup = L.nsb > 1 ? b >> 3 : 0;
            if (KQ == 6) {
                const float d = __half2float(DDp[(size_t) sup * KQ_H + row]);
#pragma unroll
                for (int h2 = 0; h2 < 2; ++h2) {
                    const int sub = b * 2 + h2;
                    const uint32_t wh = DHp[(size_t) sub * KQ_H + row];
                    const int sc = (int) (int8_t) DSp[(size_t) sub * KQ_H + row];
                    const uint32_t w0 = DLp[(size_t) (sub * 2) * KQ_H + row], w1 = DLp[(size_t) (sub * 2 + 1) * KQ_H + row];
#pragma unroll
                    for (int e = 0; e < KQ_E; ++e)
                        if (e < c) {
                            const int t = kq_dot8_6(w0, wh, hs[e][sub * 4], hs[e][sub * 4 + 1]) + kq_dot8_6(w1, wh >> 16, hs[e][sub * 4 + 2], hs[e][sub * 4 + 3]) -
                                          32 * hbs[e][sub];
                            acc[e] = fmaf((float) (t * sc), d * hd[e][b], acc[e]);
                        }
                }
            } else {
                const float d = __half2float(DDp[((size_t) sup * KQ_H + row) * 2]), dmin = __half2float(DDp[((size_t) sup * KQ_H + row) * 2 + 1]);
                const int sc = (int) DSp[(size_t) b * KQ_H + row], m = (int) DMp[(size_t) b * KQ_H + row];
                int t[KQ_E];
#pragma unroll
                for (int e = 0; e < KQ_E; ++e) t[e] = 0;
#pragma unroll
                for (int k = 0; k < 4; ++k) {
                    const uint32_t w = DLp[(size_t) (b * 4 + k) * KQ_H + row];
#pragma unroll
                    for (int e = 0; e < KQ_E; ++e)
                        if (e < c) t[e] += kq_dot8_4(w, hs[e][b * 8 + 2 * k], hs[e][b * 8 + 2 * k + 1]);
                }
#pragma unroll
                for (int e = 0; e < KQ_E; ++e)
                    if (e < c) {
                        acc[e] = fmaf((float) (t[e] * sc), d * hd[e][b], acc[e]);
                        acc[e] = fmaf(-(float) (m * hbs[e][b]), dmin * hd[e][b], acc[e]);
                    }
            }
        }
#pragma unroll
        for (int e = 0; e < KQ_E; ++e)
            if (e < c) out[(size_t) ent_dst[e0 + base + e] * KQ_H + row] = acc[e];
        __syncthreads();
    }
}

// ---- Q6_K as int8 (kq 60): kq_bench on one GM107 measured the packed Q6_K form at 320 us for 3 experts / 5 entries against ~194 us for the Q8
// kernel and 198 us for packed Q4_K - joining the 4-bit and 2-bit planes costs more instructions than the smaller reads save, so a helper
// launch is not memory-bound at decode's ~1.7 entries per expert.  This form stores q6 - 32 as int8 (exact; the Q8 kernel's planar layout and
// 4-value dot) with Q6_K's own scales: int8 per 16 inputs and fp16 d per 256.
//   gate, up   W int8 [ffs][2048]; S int8 [ffs][128]; D fp16 [ffs][8]
//   down       transposed: W uint32 [ffs/4][2048]; S int8 [ffs/16][2048]; D fp16 [nsb][2048]
struct K6uLayout { size_t GW, UW, GS, US, GD, UD, DW, DS, DD, bytes; int nsb; };
__host__ __device__ constexpr K6uLayout k6u_layout(int ffs) {
    K6uLayout L{};
    const size_t f = (size_t) ffs;
    L.nsb = ffs >= 256 ? ffs / 256 : 1;
    L.GW = 0; L.UW = f * 2048; L.GS = 2 * f * 2048; L.US = L.GS + f * 128; L.GD = L.US + f * 128; L.UD = L.GD + f * 16;
    L.DW = L.UD + f * 16; L.DS = L.DW + f * 2048; L.DD = L.DS + (f / 16) * KQ_H; L.bytes = L.DD + (size_t) L.nsb * KQ_H * 2;
    return L;
}
__device__ __forceinline__ int kq_dot4(uint32_t v, uint32_t u) {
    int t = (int) (int8_t) (v) * (int) (int8_t) (u);
    t += (int) (int8_t) (v >> 8) * (int) (int8_t) (u >> 8);
    t += (int) (int8_t) (v >> 16) * (int) (int8_t) (u >> 16);
    t += ((int32_t) v >> 24) * ((int32_t) u >> 24);
    return t;
}
template <int EC, int FFS>
__device__ __forceinline__ void k6u_gu_rows(const uint8_t* blob, int row0, int lane, int slot0, int c, const uint32_t (*xs)[KQ_H / 4],
                                            const float (*xd)[KQ_H / 32], float (*hb)[32]) {
    constexpr K6uLayout L = k6u_layout(FFS);
    for (int rr = 0; rr < 4; rr += 2) {
        float ag[2][EC], au[2][EC];
#pragma unroll
        for (int p = 0; p < 2; ++p)
#pragma unroll
            for (int e = 0; e < EC; ++e) { ag[p][e] = 0.0f; au[p][e] = 0.0f; }
        for (int j = lane; j < KQ_H / 4; j += 32) {   // word j = inputs 4j .. 4j + 3: sub-block j / 4, activation block j / 8, superblock j / 64
#pragma unroll
            for (int p = 0; p < 2; ++p) {
                const size_t row = (size_t) (row0 + rr + p);
                const uint32_t wg = reinterpret_cast<const uint32_t*>(blob + L.GW + row * KQ_H)[j];
                const uint32_t wu = reinterpret_cast<const uint32_t*>(blob + L.UW + row * KQ_H)[j];
                const int sg = (int) (int8_t) (blob + L.GS + row * 128)[j >> 2];
                const int su = (int) (int8_t) (blob + L.US + row * 128)[j >> 2];
                const float dg = __half2float(reinterpret_cast<const __half*>(blob + L.GD + row * 16)[j >> 6]);
                const float du = __half2float(reinterpret_cast<const __half*>(blob + L.UD + row * 16)[j >> 6]);
#pragma unroll
                for (int e = 0; e < EC; ++e) {
                    const uint32_t u = xs[e][j];
                    const float d = xd[e][j >> 3];
                    ag[p][e] = fmaf((float) (kq_dot4(wg, u) * sg), dg * d, ag[p][e]);
                    au[p][e] = fmaf((float) (kq_dot4(wu, u) * su), du * d, au[p][e]);
                }
            }
        }
#pragma unroll
        for (int p = 0; p < 2; ++p)
#pragma unroll
            for (int e = 0; e < EC; ++e) {
                const float a = kq_wsum(ag[p][e]), b = kq_wsum(au[p][e]);
                if (lane == 0 && e < c) hb[e][slot0 + rr + p] = a / (1.0f + expf(-a)) * b;
            }
    }
}
template <int FFS>
__global__ void __launch_bounds__(256) k6u_gu_kernel(const unsigned long long* __restrict__ grp_ptr, const int32_t* __restrict__ grp_start,
                                                    const int32_t* __restrict__ n_groups, const int32_t* __restrict__ ent_tok,
                                                    const uint8_t* __restrict__ xq, uint8_t* __restrict__ hq) {
    constexpr int ffs = FFS;
    const int g = blockIdx.y;
    if (g >= *n_groups) return;
    const int e0 = grp_start[g], cnt = grp_start[g + 1] - e0;
    const uint8_t* blob = reinterpret_cast<const uint8_t*>(grp_ptr[g]);
    __shared__ uint32_t xs[KQ_E][KQ_H / 4];
    __shared__ float xd[KQ_E][KQ_H / 32];
    __shared__ float hb[KQ_E][32];
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
    for (int base = 0; base < cnt; base += KQ_E) {
        const int c = min(KQ_E, cnt - base);
        for (int i = threadIdx.x; i < KQ_E * (KQ_H / 4); i += 256) {
            const int e = i / (KQ_H / 4), w = i % (KQ_H / 4);
            uint32_t v = 0;
            if (e < c) {
                const uint8_t* blk = xq + ((size_t) ent_tok[e0 + base + e] * (KQ_H / 32) + (w >> 3)) * 36;
                v = *reinterpret_cast<const uint32_t*>(blk + 4 + (w & 7) * 4);
            }
            xs[e][w] = v;
        }
        for (int i = threadIdx.x; i < KQ_E * (KQ_H / 32); i += 256) {
            const int e = i / (KQ_H / 32), b = i % (KQ_H / 32);
            xd[e][b] = e < c ? __half2float(*reinterpret_cast<const __half*>(xq + ((size_t) ent_tok[e0 + base + e] * (KQ_H / 32) + b) * 36)) : 0.0f;
        }
        __syncthreads();
        const int row0 = blockIdx.x * 32 + warp * 4;
        if (c == 1) k6u_gu_rows<1, FFS>(blob, row0, lane, warp * 4, c, xs, xd, hb);
        else if (c == 2) k6u_gu_rows<2, FFS>(blob, row0, lane, warp * 4, c, xs, xd, hb);
        else k6u_gu_rows<4, FFS>(blob, row0, lane, warp * 4, c, xs, xd, hb);
        __syncthreads();
        if (warp < c) {
            const float v = hb[warp][lane];
            const float amax = kq_wmax(fabsf(v));
            const float d = amax / 127.0f;
            const float id = d != 0.0f ? 1.0f / d : 0.0f;
            const int q = (int) roundf(v * id);
            float sum = kq_wsum((float) q);
            uint8_t* blk = hq + ((size_t) (e0 + base + warp) * (ffs / 32) + blockIdx.x) * 36;
            blk[4 + lane] = (uint8_t) (int8_t) q;
            if (lane == 0) {
                reinterpret_cast<__half*>(blk)[0] = __float2half(d);
                reinterpret_cast<__half*>(blk)[1] = __float2half(d * sum);
            }
        }
        __syncthreads();
    }
}
template <int FFS>
__global__ void __launch_bounds__(256) k6u_down_kernel(const unsigned long long* __restrict__ grp_ptr, const int32_t* __restrict__ grp_start,
                                                      const int32_t* __restrict__ n_groups, const int32_t* __restrict__ ent_dst,
                                                      const uint8_t* __restrict__ hq, float* __restrict__ out) {
    constexpr int ffs = FFS;
    constexpr K6uLayout L = k6u_layout(FFS);
    const int g = blockIdx.y;
    if (g >= *n_groups) return;
    const int e0 = grp_start[g], cnt = grp_start[g + 1] - e0;
    const uint8_t* blob = reinterpret_cast<const uint8_t*>(grp_ptr[g]);
    const uint32_t* DW = reinterpret_cast<const uint32_t*>(blob + L.DW);   // [ffs / 4][2048]
    const uint8_t* DS = blob + L.DS;                                       // [ffs / 16][2048]
    const __half* DD = reinterpret_cast<const __half*>(blob + L.DD);       // [nsb][2048]
    __shared__ uint32_t hs[KQ_E][KQ_FF / 4];
    __shared__ float hd[KQ_E][KQ_FF / 32];
    const int row = blockIdx.x * 256 + threadIdx.x;
    for (int base = 0; base < cnt; base += KQ_E) {
        const int c = min(KQ_E, cnt - base);
        for (int i = threadIdx.x; i < c * (ffs / 4); i += 256) {
            const int e = i / (ffs / 4), w = i % (ffs / 4);
            const uint8_t* blk = hq + ((size_t) (e0 + base + e) * (ffs / 32) + (w >> 3)) * 36;
            hs[e][w] = *reinterpret_cast<const uint32_t*>(blk + 4 + (w & 7) * 4);
        }
        if (threadIdx.x < c * (ffs / 32)) {
            const int e = threadIdx.x / (ffs / 32), b = threadIdx.x % (ffs / 32);
            hd[e][b] = __half2float(*reinterpret_cast<const __half*>(hq + ((size_t) (e0 + base + e) * (ffs / 32) + b) * 36));
        }
        __syncthreads();
        float acc[KQ_E];
#pragma unroll
        for (int e = 0; e < KQ_E; ++e) acc[e] = 0.0f;
        for (int b = 0; b < ffs / 32; ++b) {
            const float d = __half2float(DD[(size_t) (L.nsb > 1 ? b >> 3 : 0) * KQ_H + row]);
#pragma unroll
            for (int h2 = 0; h2 < 2; ++h2) {
                const int sub = b * 2 + h2;
                const int sc = (int) (int8_t) DS[(size_t) sub * KQ_H + row];
                int t[KQ_E];
#pragma unroll
                for (int e = 0; e < KQ_E; ++e) t[e] = 0;
#pragma unroll
                for (int k = 0; k < 4; ++k) {
                    const uint32_t w = DW[(size_t) (sub * 4 + k) * KQ_H + row];
#pragma unroll
                    for (int e = 0; e < KQ_E; ++e)
                        if (e < c) t[e] += kq_dot4(w, hs[e][sub * 4 + k]);
                }
#pragma unroll
                for (int e = 0; e < KQ_E; ++e)
                    if (e < c) acc[e] = fmaf((float) (t[e] * sc), d * hd[e][b], acc[e]);
            }
        }
#pragma unroll
        for (int e = 0; e < KQ_E; ++e)
            if (e < c) out[(size_t) ent_dst[e0 + base + e] * KQ_H + row] = acc[e];
        __syncthreads();
    }
}

// ---- host side: GGUF K-quant rows -> integers ----
// one 256-value superblock: q (0..63 or 0..15), the sub-block scales (16 or 8) and mins (Q4_K: 8), d and dmin as fp16 bits
inline void kq_super(int kq_in, const uint8_t* blk, uint8_t* q, int8_t* sc, uint8_t* mn, uint16_t* d, uint16_t* dmin) {
    const int kq = kq_in == 60 ? 6 : kq_in;
    if (kq == 6) {   // block_q6_K: ql[128], qh[64], scales[16], d
        const uint8_t *ql = blk, *qh = blk + 128;
        for (int n = 0; n < 2; ++n) {
            const uint8_t *l = ql + 64 * n, *h = qh + 32 * n;
            uint8_t* y = q + 128 * n;
            for (int i = 0; i < 32; ++i) {
                y[i] = (uint8_t) ((l[i] & 15) | (((h[i] >> 0) & 3) << 4));
                y[i + 32] = (uint8_t) ((l[i + 32] & 15) | (((h[i] >> 2) & 3) << 4));
                y[i + 64] = (uint8_t) ((l[i] >> 4) | (((h[i] >> 4) & 3) << 4));
                y[i + 96] = (uint8_t) ((l[i + 32] >> 4) | (((h[i] >> 6) & 3) << 4));
            }
        }
        std::memcpy(sc, blk + 192, 16);
        std::memcpy(d, blk + 208, 2);
        *dmin = 0;
    } else {   // block_q4_K: d, dmin, scales[12], qs[128]
        std::memcpy(d, blk, 2);
        std::memcpy(dmin, blk + 2, 2);
        const uint8_t *s = blk + 4, *qs = blk + 16;
        for (int j = 0; j < 8; ++j) {   // get_scale_min_k4
            if (j < 4) { sc[j] = (int8_t) (s[j] & 63); mn[j] = (uint8_t) (s[j + 4] & 63); }
            else { sc[j] = (int8_t) ((s[j + 4] & 15) | ((s[j - 4] >> 6) << 4)); mn[j] = (uint8_t) ((s[j + 4] >> 4) | ((s[j] >> 6) << 4)); }
        }
        for (int j = 0; j < 4; ++j)
            for (int i = 0; i < 32; ++i) {
                q[64 * j + i] = (uint8_t) (qs[32 * j + i] & 15);
                q[64 * j + 32 + i] = (uint8_t) (qs[32 * j + i] >> 4);
            }
    }
}
inline size_t kq_super_bytes(int kq) { return kq == 4 ? 144 : 210; }
inline uint32_t kq_word_l(const uint8_t* q) { uint32_t w = 0; for (int k = 0; k < 8; ++k) w |= (uint32_t) (q[k] & 15) << (4 * k); return w; }
inline uint32_t kq_word_h(const uint8_t* q) { uint32_t w = 0; for (int k = 0; k < 16; ++k) w |= (uint32_t) ((q[k] >> 4) & 3) << (2 * k); return w; }
}  // namespace

// kq: 4 (Q4_K, packed), 6 (Q6_K, packed) or 60 (Q6_K as int8).  The slot's bytes for 512 / nslices intermediate rows.
size_t kq_slot_bytes(int kq, int nslices) { return kq == 60 ? k6u_layout(KQ_FF / nslices).bytes : kq_layout(kq, KQ_FF / nslices).bytes; }

namespace {
void k6u_relayout(const uint8_t* blob, size_t up_off, size_t down_off, uint8_t* dst, int slice, int nslices) {
    const int ffs = KQ_FF / nslices, r0 = slice * ffs;
    const K6uLayout L = k6u_layout(ffs);
    uint8_t q[KQ_H];
    int8_t sc[KQ_H / 16];
    uint8_t mn[8];
    uint16_t d[8], dm;
    auto rows = [&](const uint8_t* src, size_t oW, size_t oS, size_t oD) {
        for (int r = 0; r < ffs; ++r) {
            const uint8_t* row = src + (size_t) (r0 + r) * 8 * 210;
            for (int s = 0; s < 8; ++s) kq_super(6, row + (size_t) s * 210, q + 256 * s, sc + 16 * s, mn, d + s, &dm);
            for (int i = 0; i < KQ_H; ++i) dst[oW + (size_t) r * KQ_H + i] = (uint8_t) (int8_t) ((int) q[i] - 32);
            std::memcpy(dst + oS + (size_t) r * 128, sc, 128);
            std::memcpy(dst + oD + (size_t) r * 16, d, 16);
        }
    };
    rows(blob, L.GW, L.GS, L.GD);
    rows(blob + up_off, L.UW, L.US, L.UD);
    const int sup0 = r0 / 256;
    for (int r = 0; r < KQ_H; ++r) {
        const uint8_t* row = blob + down_off + (size_t) r * 2 * 210;
        for (int s = 0; s < 2; ++s) kq_super(6, row + (size_t) s * 210, q + 256 * s, sc + 16 * s, mn, d + s, &dm);
        for (int w = 0; w < ffs / 4; ++w)
            for (int k = 0; k < 4; ++k) dst[L.DW + ((size_t) w * KQ_H + r) * 4 + k] = (uint8_t) (int8_t) ((int) q[r0 + 4 * w + k] - 32);
        for (int i = 0; i < ffs / 16; ++i) dst[L.DS + (size_t) i * KQ_H + r] = (uint8_t) sc[r0 / 16 + i];
        for (int s = 0; s < L.nsb; ++s) std::memcpy(dst + L.DD + ((size_t) s * KQ_H + r) * 2, d + sup0 + s, 2);
    }
}
}  // namespace

// One GGUF expert blob (rows of K-quant superblocks: gate, up, down) -> slice `slice` of `nslices` of the planar slot.
void kq_relayout(int kq, const uint8_t* blob, size_t up_off, size_t down_off, uint8_t* dst, int slice, int nslices) {
    if (kq == 60) { k6u_relayout(blob, up_off, down_off, dst, slice, nslices); return; }
    const int ffs = KQ_FF / nslices, r0 = slice * ffs;
    const KqLayout L = kq_layout(kq, ffs);
    const size_t sbb = kq_super_bytes(kq);
    const int nsub = kq == 6 ? 16 : 8;   // sub-blocks per superblock
    uint8_t q[KQ_H];
    int8_t sc[KQ_H / 16];
    uint8_t mn[KQ_H / 32];
    uint16_t d[8], dm[8];
    auto rows = [&](const uint8_t* src, size_t oL, size_t oH, size_t oS, size_t oM, size_t oD) {
        for (int r = 0; r < ffs; ++r) {
            const uint8_t* row = src + (size_t) (r0 + r) * 8 * sbb;
            for (int s = 0; s < 8; ++s) kq_super(kq, row + (size_t) s * sbb, q + 256 * s, sc + nsub * s, mn + 8 * s, d + s, dm + s);
            for (int j = 0; j < 256; ++j) { const uint32_t w = kq_word_l(q + 8 * j); std::memcpy(dst + oL + ((size_t) r * 256 + j) * 4, &w, 4); }
            if (kq == 6) {
                for (int i = 0; i < 128; ++i) { const uint32_t w = kq_word_h(q + 16 * i); std::memcpy(dst + oH + ((size_t) r * 128 + i) * 4, &w, 4); }
                std::memcpy(dst + oS + (size_t) r * 128, sc, 128);
                std::memcpy(dst + oD + (size_t) r * 16, d, 16);
            } else {
                std::memcpy(dst + oS + (size_t) r * 64, sc, 64);
                std::memcpy(dst + oM + (size_t) r * 64, mn, 64);
                std::memcpy(dst + oD + (size_t) r * 32, d, 16);
                std::memcpy(dst + oD + (size_t) r * 32 + 16, dm, 16);
            }
        }
    };
    rows(blob, L.GL, L.GH, L.GS, L.GM, L.GD);
    rows(blob + up_off, L.UL, L.UH, L.US, L.UM, L.UD);
    // down, transposed, the slice's inputs [r0, r0 + ffs) only
    const int sup0 = r0 / 256, sub = L.dsub;
    for (int r = 0; r < KQ_H; ++r) {
        const uint8_t* row = blob + down_off + (size_t) r * 2 * sbb;
        for (int s = 0; s < 2; ++s) kq_super(kq, row + (size_t) s * sbb, q + 256 * s, sc + nsub * s, mn + 8 * s, d + s, dm + s);
        for (int w = 0; w < ffs / 8; ++w) { const uint32_t v = kq_word_l(q + r0 + 8 * w); std::memcpy(dst + L.DL + ((size_t) w * KQ_H + r) * 4, &v, 4); }
        if (kq == 6)
            for (int i = 0; i < ffs / 16; ++i) { const uint32_t v = kq_word_h(q + r0 + 16 * i); std::memcpy(dst + L.DH + ((size_t) i * KQ_H + r) * 4, &v, 4); }
        for (int i = 0; i < ffs / sub; ++i) dst[L.DS + (size_t) i * KQ_H + r] = (uint8_t) sc[r0 / sub + i];
        if (kq == 4)
            for (int i = 0; i < ffs / 32; ++i) dst[L.DM + (size_t) i * KQ_H + r] = mn[r0 / 32 + i];
        for (int s = 0; s < L.nsb; ++s) {
            if (kq == 6) std::memcpy(dst + L.DD + ((size_t) s * KQ_H + r) * 2, d + sup0 + s, 2);
            else {
                std::memcpy(dst + L.DD + ((size_t) s * KQ_H + r) * 4, d + sup0 + s, 2);
                std::memcpy(dst + L.DD + ((size_t) s * KQ_H + r) * 4 + 2, dm + sup0 + s, 2);
            }
        }
    }
}

void kq_expert_grouped(int kq, const unsigned long long* grp_ptr, const int32_t* grp_start, const int32_t* n_groups, const int32_t* ent_dst,
                       const int32_t* ent_tok, int groups, const void* x_q8_1, void* scratch, float* out, void* stream, int ffs) {
    if (groups <= 0) return;
    cudaStream_t s = (cudaStream_t) stream;
    const auto* xq = static_cast<const uint8_t*>(x_q8_1);
    auto* hq = static_cast<uint8_t*>(scratch);
    const dim3 gg((unsigned) (ffs / 32), (unsigned) groups), gd(KQ_H / 256, (unsigned) groups);
#define KQ_LAUNCH(K, F) do { kq_gu_kernel<K, F><<<gg, 256, 0, s>>>(grp_ptr, grp_start, n_groups, ent_tok, xq, hq); \
                             kq_down_kernel<K, F><<<gd, 256, 0, s>>>(grp_ptr, grp_start, n_groups, ent_dst, hq, out); } while (0)
#define K6U_LAUNCH(F) do { k6u_gu_kernel<F><<<gg, 256, 0, s>>>(grp_ptr, grp_start, n_groups, ent_tok, xq, hq); \
                           k6u_down_kernel<F><<<gd, 256, 0, s>>>(grp_ptr, grp_start, n_groups, ent_dst, hq, out); } while (0)
    if (kq == 60) {
        if (ffs == 512) K6U_LAUNCH(512); else if (ffs == 256) K6U_LAUNCH(256); else if (ffs == 64) K6U_LAUNCH(64); else K6U_LAUNCH(128);
    } else if (kq == 6) {
        if (ffs == 512) KQ_LAUNCH(6, 512); else if (ffs == 256) KQ_LAUNCH(6, 256); else if (ffs == 64) KQ_LAUNCH(6, 64); else KQ_LAUNCH(6, 128);
    } else {
        if (ffs == 512) KQ_LAUNCH(4, 512); else if (ffs == 256) KQ_LAUNCH(4, 256); else if (ffs == 64) KQ_LAUNCH(4, 64); else KQ_LAUNCH(4, 128);
    }
#undef KQ_LAUNCH
#undef K6U_LAUNCH
}
}  // namespace strata::kernels
