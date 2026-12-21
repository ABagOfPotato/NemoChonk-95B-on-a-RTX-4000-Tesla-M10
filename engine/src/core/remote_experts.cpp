#include "strata/core/remote_experts.hpp"
#include "strata/core/pf_helper_share.hpp"   // HomeAI patch 0012
#include <future>
#include <thread>
#include <immintrin.h>
#if defined(__linux__)
#include <pthread.h>
#include <sched.h>
#endif
#include "strata/core/device.hpp"   // primary_device() (STRATA_PRIMARY_DEVICE)
#include "strata/core/remote_expert_opt.hpp"

#include "strata/kernels/cpu/expert_layout.hpp"
#include "strata/kernels/cpu/hadamard.hpp"
#include "strata/kernels/iq_kernels.hpp"
#include "strata/kernels/quantize_act.hpp"
#include "strata/kernels/s2_expert_grouped.hpp"
#include "strata/kernels/window_limits.hpp"

#include <algorithm>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>

namespace strata::kernels {   // HomeAI patch 0006 (src/core/remote_expert_opt.cu): the planar Q8 helper kernel for GM107
void q8p_expert_grouped(const unsigned long long* grp_ptr, const int32_t* grp_start, const int32_t* n_groups, const int32_t* ent_dst, const int32_t* ent_tok,
                        int groups, const void* x_q8_1, void* scratch, float* out, void* stream, int ffs);
void q8p_relayout(const uint8_t* blob, size_t up_off, size_t down_off, uint8_t* dst, int slice, int nslices);
size_t q8p_slot_bytes(int nslices);
void q8p_unlayout(const unsigned long long* slot_ptr, int n, uint8_t* out, void* stream, int ffs);
void q8p_spin(int iters, unsigned* sink, void* stream);
// HomeAI patch 0017: the same for K-quant experts; kq = 4 (Q4_K packed), 6 (Q6_K packed), 60 (Q6_K as int8)
void kq_expert_grouped(int kq, const unsigned long long* grp_ptr, const int32_t* grp_start, const int32_t* n_groups, const int32_t* ent_dst,
                       const int32_t* ent_tok, int groups, const void* x_q8_1, void* scratch, float* out, void* stream, int ffs);
void kq_relayout(int kq, const uint8_t* blob, size_t up_off, size_t down_off, uint8_t* dst, int slice, int nslices);
size_t kq_slot_bytes(int kq, int nslices);
}
namespace strata::core {
namespace {
// STRATA_REMOTE_Q8P=1 and every layer Q8_0 / Q8_0 at 2048 x 512 without a Hadamard fold: the helpers keep their experts planar and run q8p_expert_grouped
// HomeAI patch 0017: the experts' form on the helpers.  0 = not planar, 8 = Q8_0 (patch 0006), 4 = Q4_K packed, 60 = Q6_K as int8,
// 6 = Q6_K packed (STRATA_REMOTE_KQ6=packed: smaller slots, slower kernel).  The K-quant forms need STRATA_REMOTE_Q8S (their slot is not the
// blob's size, and only the sliced path sizes slots itself) and cannot be a weight source for prompt reading (no un-layout kernel).
int planar_kind() {
    static const int kind = [] {
        const char* v = std::getenv("STRATA_REMOTE_Q8P");
        if (!(v && v[0] == '1')) return 0;
        const auto& lay = strata::kernels::cpu::expert_layout();
        if (!lay.native || lay.fmt.empty()) return 0;
        const int gu = lay.fmt[0].gu_type, d = lay.fmt[0].d_type;
        for (const auto& f : lay.fmt)
            if (f.gu_type != gu || f.d_type != d || f.n_embd != 2048 || f.n_ff != 512 || f.had_gu || f.had_d) return 0;
        if (gu == 8 && d == 8) {
            std::fprintf(stderr, "strata generate: STRATA_REMOTE_Q8P=1: helper GPUs keep Q8_0 experts planar and run the GM107 kernel (HomeAI patch 0006)\n");
            return 8;
        }
        if (!((gu == 14 && d == 14) || (gu == 12 && d == 12))) return 0;
        const char* sl = std::getenv("STRATA_REMOTE_Q8S");
        const int k = sl ? std::atoi(sl) : 0;
        const char* src = std::getenv("STRATA_PREFILL_HELPER_SOURCE");
        if (!(k == 2 || k == 4 || k == 8) || (src && src[0] == '1')) {
            std::fprintf(stderr, "strata generate: STRATA_REMOTE_Q8P=1 with K-quant experts needs STRATA_REMOTE_Q8S=2|4|8 and no STRATA_PREFILL_HELPER_SOURCE: the generic helper kernel runs\n");
            return 0;
        }
        const char* p6 = std::getenv("STRATA_REMOTE_KQ6");
        const int kind = gu == 12 ? 4 : (p6 && std::strcmp(p6, "packed") == 0 ? 6 : 60);
        std::fprintf(stderr, "strata generate: STRATA_REMOTE_Q8P=1: helper GPUs keep %s experts planar (%s) and run the GM107 K-quant kernel (HomeAI patch 0017)\n",
                     gu == 12 ? "Q4_K" : "Q6_K", kind == 60 ? "as int8" : "packed");
        return kind;
    }();
    return kind;
}
bool q8p_mode() { return planar_kind() != 0; }
size_t pl_slot_bytes(int nslices) { const int k = planar_kind(); return k == 8 ? strata::kernels::q8p_slot_bytes(nslices) : strata::kernels::kq_slot_bytes(k, nslices); }
void pl_relayout(const uint8_t* blob, size_t up_off, size_t down_off, uint8_t* dst, int slice, int nslices) {
    const int k = planar_kind();
    if (k == 8) strata::kernels::q8p_relayout(blob, up_off, down_off, dst, slice, nslices);
    else strata::kernels::kq_relayout(k, blob, up_off, down_off, dst, slice, nslices);
}
void pl_grouped(const unsigned long long* grp_ptr, const int32_t* grp_start, const int32_t* n_groups, const int32_t* ent_dst, const int32_t* ent_tok,
                int groups, const void* x_q8_1, void* scratch, float* out, void* stream, int ffs) {
    const int k = planar_kind();
    if (k == 8) strata::kernels::q8p_expert_grouped(grp_ptr, grp_start, n_groups, ent_dst, ent_tok, groups, x_q8_1, scratch, out, stream, ffs);
    else strata::kernels::kq_expert_grouped(k, grp_ptr, grp_start, n_groups, ent_dst, ent_tok, groups, x_q8_1, scratch, out, stream, ffs);
}

// HomeAI patch 0010: STRATA_REMOTE_Q8S=N (2 or 4, with STRATA_REMOTE_Q8P=1 and N helper GPUs): every helper holds slice r of N of EVERY expert of the
// same list (not N disjoint sets of whole experts), computes its share of each routed expert, and the host adds the N partial rows.
int q8s_slices() {
    static const int n = [] {
        const char* v = std::getenv("STRATA_REMOTE_Q8S");
        const int k = v ? std::atoi(v) : 0;
        return (k == 2 || k == 4 || k == 8) && q8p_mode() ? k : 0;   // (8: two M10 cards, patch 0013)
    }();
    return n;
}
int q8s_opened = 0;                                              // helpers opened so far = the next slice index
std::vector<strata::core::RemoteExperts*> q8s_helpers;           // patch 0012: the helpers in slice order (the prompt-reading share)
bool q8s_pf_run(int64_t layer, const float* x, int64_t T, const strata::core::PfHelperJob* jobs, int n, std::string& err);
std::vector<std::pair<int32_t, int32_t>> q8s_list;               // the experts slice 0 took: every later slice holds exactly these
}
namespace {
constexpr int64_t H = strata::kernels::cpu::H;
constexpr int64_t FF = strata::kernels::cpu::FF;
constexpr int64_t CAP = strata::kernels::kWindowMaxT * 10;   // a window's rows x top-10

// Small enough to copy as one pinned buffer per layer. The kernels read the
// individual arrays through pointers into the same device allocation.
struct RemoteMeta {
    unsigned long long ptr[CAP];
    int32_t start[CAP + 1];
    int32_t dst[CAP];
    int32_t tok[CAP];
    int32_t count;
};

struct DeviceScope {
    int previous = -1;
    bool ok = false;
    cudaError_t status = cudaSuccess;
    const char* failed_step = nullptr;
    explicit DeviceScope(int device) {
        status = cudaGetDevice(&previous);
        if (status != cudaSuccess) {
            previous = -1;
            failed_step = "cudaGetDevice";
            return;
        }
        status = cudaSetDevice(device);
        if (status != cudaSuccess) {
            failed_step = "cudaSetDevice";
            return;
        }
        ok = true;
    }
    ~DeviceScope() { if (previous >= 0) cudaSetDevice(previous); }
    std::string error(int device) const {
        return std::string("CUDA") + std::to_string(device) + " experts: " +
               (failed_step ? failed_step : "device switch") +
               "(" + std::to_string(device) + ") failed: " + cudaGetErrorString(status) +
               " (CUDA error " + std::to_string((int) status) + ")";
    }
};

bool check(cudaError_t result, const char* what, std::string& err, int device) {
    if (result == cudaSuccess) return true;
    err = "CUDA" + std::to_string(device) + " experts: " + what + ": " + cudaGetErrorString(result);
    return false;
}
} // namespace

// HomeAI patch 0021 (remote_ipc.inc): helper GPUs in another process
namespace ripc { const char* client_tag(); }
static bool g_ripc_server = false;   // this process is the helper server: its device 0 is a helper, there is no primary here
RemoteExperts::~RemoteExperts() { close(); }

bool RemoteExperts::preflight(int device, double& free_gib, std::string& err) {
    if (ripc::client_tag()) return ipc_preflight(device, free_gib, err);
    int count = 0;
    if (!check(cudaGetDeviceCount(&count), "cudaGetDeviceCount", err, device)) return false;
    if (device < 0 || device >= count) {
        err = "CUDA" + std::to_string(device) + " experts: CUDA device is not visible";
        return false;
    }
    if (device == primary_device() && !g_ripc_server) {   // the primary may be any visible ordinal; the helper cannot be it
        err = "CUDA" + std::to_string(device) + " experts: the helper cannot be the primary device "
                                                 "(STRATA_PRIMARY_DEVICE)";
        return false;
    }
    // The layer waits for this GPU on the CPU pool's critical path: spin instead of sleeping, whose wake-up
    // costs more than a small expert batch takes (measured: ~0.3 ms per round trip on Windows).  Only possible
    // before the device's context exists, so first thing; STRATA_REMOTE_SPIN=0 keeps the driver's default.
#if !defined(STRATA_USE_HIP) && !defined(STRATA_GPU_METAL)
    const char* spin = std::getenv("STRATA_REMOTE_SPIN");
    if (!(spin && spin[0] == '0')) cudaInitDevice(device, cudaDeviceScheduleSpin | cudaDeviceMapHost, 0);
    cudaGetLastError();
#endif
    // HIP has no cudaInitDevice equivalent; retain its default scheduling policy.
    DeviceScope scope(device);
    if (!scope.ok) { err = scope.error(device); return false; }
    size_t free_bytes = 0, total_bytes = 0;
    if (!check(cudaMemGetInfo(&free_bytes, &total_bytes), "preflight free memory", err, device)) return false;
    free_gib = (double) free_bytes / 1073741824.0;
    return true;
}

void RemoteExperts::close() {
    if (ipc_) { ipc_close(); return; }
    if (par_thread_.joinable()) { par_quit_.store(true); par_thread_.join(); par_quit_.store(false); par_state_.store(0); }
    if (device_ < 0) return;
    DeviceScope scope(device_);
    if (scope.ok) {
        if (stream_) cudaStreamSynchronize(stream_);
        if (read_stream_) cudaStreamSynchronize(read_stream_);
        cache_.close();
        if (d_x_) cudaFree(d_x_);
        if (d_out_) cudaFree(d_out_);
        if (d_q8_) cudaFree(d_q8_);
        if (d_scales_) cudaFree(d_scales_);
        if (d_xr_) cudaFree(d_xr_);
        if (d_scratch_) cudaFree(d_scratch_);
        if (d_meta_) cudaFree(d_meta_);
        if (h_x_) cudaFreeHost(h_x_);
        if (h_out_) cudaFreeHost(h_out_);
        if (h_meta_) cudaFreeHost(h_meta_);
        if (stream_) cudaStreamDestroy(stream_);
        if (read_stream_) cudaStreamDestroy(read_stream_);
    }
    device_ = -1;
    stream_ = nullptr;
    read_stream_ = nullptr;
    h_x_ = h_out_ = d_x_ = d_out_ = nullptr;
    h_meta_ = d_meta_ = nullptr;
    d_q8_ = nullptr;
    d_scales_ = nullptr;
    d_xr_ = nullptr;
    d_sx_ = d_sh_ = nullptr;
    d_scratch_ = nullptr;
    d_start_ = d_dst_ = d_tok_ = d_count_ = nullptr;
    d_ptr_ = nullptr;
    original_row_.clear();
    layers_present_.clear();
}

bool RemoteExperts::open(int device, int slots, int64_t layers, int64_t experts,
                         const std::vector<std::pair<int32_t, int32_t>>& ranked,
                         const ExpertCache& primary, ExpertSource& source,
                         std::vector<uint8_t>& claimed, std::string& err, bool auto_size) {
    close();
    if (ripc::client_tag()) return ipc_open(device, slots, layers, experts, ranked, primary, source, claimed, err, auto_size);
    int count = 0;
    if (!check(cudaGetDeviceCount(&count), "cudaGetDeviceCount", err, device)) return false;
    if (device < 0 || device >= count || slots <= 0 || ranked.empty() ||
        layers <= 0 || experts <= 0 || claimed.size() != (size_t) layers * (size_t) experts ||
        (device == primary_device() && !g_ripc_server)) {   // the helper cannot be the primary device (any visible ordinal)
        err = "CUDA" + std::to_string(device) + " experts: need the device, ranked experts and positive slot count";
        return false;
    }
    DeviceScope scope(device);
    if (!scope.ok) { err = scope.error(device); return false; }
    device_ = device;
    n_expert_ = experts;
    const auto& lay = strata::kernels::cpu::expert_layout();
    size_t free_bytes = 0, total_bytes = 0;
    if (!check(cudaMemGetInfo(&free_bytes, &total_bytes), "free memory", err, device)) { close(); return false; }
    uint64_t needed = 0;
    std::vector<std::pair<int32_t, int32_t>> selected;
    selected.reserve((size_t) std::min<int64_t>(slots, layers * experts));
    std::vector<uint8_t> picked(claimed.size(), 0);
    const int q8s = q8s_slices();
    const uint64_t q8s_bytes = q8s ? (uint64_t) pl_slot_bytes(q8s) : 0;
    if (q8s) q8s_slice_ = q8s_opened++;
    if (q8s && q8s_slice_ >= q8s) { err = "STRATA_REMOTE_Q8S: more helper GPUs than slices"; close(); return false; }
    if (q8s && q8s_slice_ > 0) {   // the same experts as slice 0, whatever was claimed since
        selected = q8s_list;
        needed = (uint64_t) selected.size() * ((q8s_bytes + 255) / 256 * 256);
    } else
    for (const auto& pair : ranked) {
        if (pair.first < 0 || pair.first >= layers || pair.second < 0 || pair.second >= experts) continue;
        const size_t index = (size_t) pair.first * (size_t) experts + (size_t) pair.second;
        if (primary.slot_of(pair.first, pair.second) < 0 && !claimed[index] && !picked[index]) {
#if defined(STRATA_HAVE_Q4S)
            const uint64_t bytes = lay.native ? (lay.blob_bytes(pair.first, pair.second) + 255) / 256 * 256 : lay.max_blob;
#else
            const uint64_t bytes = q8s ? (q8s_bytes + 255) / 256 * 256 : lay.native ? (lay.blob_bytes(pair.first) + 255) / 256 * 256 : lay.max_blob;
#endif
            if (auto_size && needed + bytes + (512ull << 20) > free_bytes) break;
            selected.push_back(pair);
            needed += bytes;
            picked[index] = 1;
            if ((int) selected.size() >= slots) break;
        }
    }
    if (selected.empty()) {
        err = "CUDA" + std::to_string(device) + (auto_size ? " experts: no unclaimed expert fits with 512 MiB free"
                                                          : " experts: no unclaimed experts remain");
        close(); return false;
    }
    if (q8s && q8s_slice_ == 0) q8s_list = selected;
    if (q8s) {   // patch 0012: once every slice is open the helpers can take part of the prompt path's CPU share (STRATA_PF_HELPER_FRAC)
        if (q8s_slice_ == 0) q8s_helpers.clear();
        q8s_helpers.push_back(this);
        const char* fv = std::getenv("STRATA_PF_HELPER_FRAC");
        const double frac = fv ? std::atof(fv) : 0.0;
        if (q8s_slice_ == q8s - 1 && frac > 0.0) {
            auto& hs = strata::core::g_pf_helper_share;
            hs.frac = std::min(frac, 1.0);
            hs.holds = [](int64_t l, int32_t e) { return !q8s_helpers.empty() && q8s_helpers[0]->holds(l, e); };
            hs.run = q8s_pf_run;
            std::fprintf(stderr, "strata generate: STRATA_PF_HELPER_FRAC=%.2f: the helper GPUs take that part of the prompt path's CPU-share rows (HomeAI patch 0012)\n", hs.frac);
        }
    }
    std::vector<int64_t> sizes;
    if (lay.native) {
        sizes.reserve(selected.size());
#if defined(STRATA_HAVE_Q4S)
        for (const auto& pair : selected) sizes.push_back((int64_t) lay.blob_bytes(pair.first, pair.second));
#else
        for (const auto& pair : selected) sizes.push_back(q8s ? (int64_t) q8s_bytes : (int64_t) lay.blob_bytes(pair.first));
#endif
    }
    // Leave room for the CUDA context, staging and later driver allocations, especially under WDDM.
    if (needed + (512ull << 20) > free_bytes) {
        err = "CUDA" + std::to_string(device) + " experts: slots leave less than 512 MiB free; reduce --expert-cache-device" + std::to_string(device);
        close(); return false;
    }
    const bool cache_ok = lay.native ? cache_.open_sized(sizes, layers, experts, err)
                                     : cache_.open((int64_t) selected.size(), layers, experts,
                                                   (int64_t) lay.max_blob, err);
    if (!cache_ok) { err = "CUDA" + std::to_string(device) + " experts: " + err; close(); return false; }
    std::vector<uint8_t> q8p_buf, q8p_first;
    for (const auto& pair : selected) {
        const int32_t slot = cache_.admit(pair.first, pair.second);
        const uint8_t* blob = source.blob(pair.first, pair.second);
        if (blob && q8p_mode()) {   // patch 0006: the slot holds the planar layout (same bytes, re-ordered on the host)
            const auto& f0 = lay.fmt[(size_t) pair.first];   // (patch 0017: the blob's own types, not Q8_0's offsets)
            const auto L = strata::kernels::native_expert_layout(f0.gu_type, f0.d_type, 2048, 512);
            q8p_buf.resize(q8s ? (size_t) q8s_bytes : (size_t) lay.blob_bytes(pair.first));
            pl_relayout(blob, L.up_off, L.down_off, q8p_buf.data(), q8s ? q8s_slice_ : 0, q8s ? q8s : 1);
            blob = q8p_buf.data();
            if (q8p_first.empty()) q8p_first = q8p_buf;
        }
#if defined(STRATA_HAVE_Q4S)
        if (slot < 0 || !blob || !cache_.fill_slot_blocking(slot, blob, err, (int64_t) lay.blob_bytes(pair.first, pair.second))) {
#else
        if (slot < 0 || !blob || !cache_.fill_slot_blocking(slot, blob, err, q8s ? (int64_t) q8s_bytes : (int64_t) lay.blob_bytes(pair.first))) {
#endif
            err = "CUDA" + std::to_string(device) + " experts: " +
                  (err.empty() ? "cache fill failed" : err);
            close(); return false;
        }
    }
    const auto& first = selected.front();
    if (!cache_.verify_slot(cache_.slot_of(first.first, first.second), q8p_first.empty() ? source.blob(first.first, first.second) : q8p_first.data(),
#if defined(STRATA_HAVE_Q4S)
                            err, (int64_t) lay.blob_bytes(first.first, first.second))) {
#else
                            err, q8s ? (int64_t) q8s_bytes : (int64_t) lay.blob_bytes(first.first))) {
#endif
        err = "CUDA" + std::to_string(device) + " experts: " + err;
        close(); return false;
    }

    const size_t scratch = std::max<size_t>(
        (size_t) strata::kernels::moe_hit_grouped_scratch_bytes(CAP, H, FF),
        strata::kernels::native_expert_scratch_bytes(CAP, FF));
    const size_t meta_bytes = sizeof(RemoteMeta) + (remote_opt_ ? remote_opt_->metadata_bytes() : 0);
    const bool allocated =
        check(cudaStreamCreateWithFlags(&stream_, cudaStreamNonBlocking), "stream", err, device) &&
        check(cudaHostAlloc((void**) &h_x_, (size_t) CAP * H * sizeof(float), cudaHostAllocPortable | cudaHostAllocMapped), "input staging", err, device) &&
        check(cudaHostAlloc((void**) &h_out_, (size_t) CAP * H * sizeof(float), cudaHostAllocPortable | cudaHostAllocMapped), "result staging", err, device) &&
        check(cudaHostAlloc(&h_meta_, meta_bytes, cudaHostAllocPortable), "metadata staging", err, device) &&
        check(cudaMalloc((void**) &d_x_, (size_t) CAP * H * sizeof(float)), "input", err, device) &&
        check(cudaMalloc((void**) &d_out_, (size_t) CAP * H * sizeof(float)), "result", err, device) &&
        check(cudaMalloc((void**) &d_q8_, (size_t) CAP * (H / 32) * 36), "activation", err, device) &&
        check(cudaMalloc((void**) &d_scales_, (size_t) CAP * (H / 32) * sizeof(float)), "activation scales", err, device) &&
        check(cudaMalloc(&d_scratch_, scratch), "scratch", err, device) &&
        check(cudaMalloc(&d_meta_, meta_bytes), "group metadata", err, device) &&
        (!strata::kernels::cpu::hadamard_spec().any() ||
         check(cudaMalloc((void**) &d_xr_, (size_t) CAP * H * sizeof(float)), "rotated input", err, device));
    if (!allocated) { close(); return false; }
    if (!check(cudaStreamCreateWithFlags(&read_stream_, cudaStreamNonBlocking), "cache read stream", err, device)) {
        close();
        return false;
    }
    if (strata::kernels::cpu::hadamard_spec().any()) {   // APR: this device's copies of the sign vectors
        d_sx_ = strata::kernels::hadamard_device_signs(strata::kernels::cpu::hadamard_signs((int) H), (int) H);
        d_sh_ = strata::kernels::hadamard_device_signs(strata::kernels::cpu::hadamard_signs((int) FF), (int) FF);
    }
    // Zero-copy: the helper reads its input from, and writes its compact rows into, the pinned host buffers
    // directly - two copies fewer per layer, each of which is a PCIe round trip.  STRATA_REMOTE_ZEROCOPY=0 copies.
    const char* zc = std::getenv("STRATA_REMOTE_ZEROCOPY");
    zero_copy_ = !(zc && zc[0] == '0') &&
                 cudaHostGetDevicePointer((void**) &z_x_, h_x_, 0) == cudaSuccess &&
                 cudaHostGetDevicePointer((void**) &z_out_, h_out_, 0) == cudaSuccess;
    cudaGetLastError();
    auto* meta = (RemoteMeta*) d_meta_;
    d_ptr_ = meta->ptr;
    d_start_ = meta->start;
    d_dst_ = meta->dst;
    d_tok_ = meta->tok;
    d_count_ = &meta->count;
    owned_.resize(CAP);
    layers_present_.assign((size_t) layers, 0);
    group_of_.resize(CAP);
    group_id_.reserve(CAP);
    ptr_.reserve(CAP);
    start_.reserve(CAP + 1);
    dst_.reserve(CAP);
    tok_.reserve(CAP);
    original_row_.reserve(CAP);
    computed_ = 0;
    launched_layers_ = 0;
    returned_bytes_ = full_row_bytes_ = 0;
    for (const auto& pair : selected) {
        layers_present_[(size_t) pair.first] = 1;
        claimed[(size_t) pair.first * (size_t) experts + (size_t) pair.second] = 1;
    }
    return true;
}

bool RemoteExperts::begin(int64_t layer, const float* x, const int32_t* ids, int64_t n_tok,
                          int64_t k, const int32_t* kind, const int32_t* primary_res,
                          std::string& err) {
    if (ipc_) return ipc_begin(layer, x, ids, n_tok, k, kind, primary_res, err);
    // cumulative host time in here (staging and launches), reported per request by the driver
    struct Timer { double& acc; std::chrono::steady_clock::time_point t0 = std::chrono::steady_clock::now();
        ~Timer() { acc += std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count(); } } timer{ms_begin_};
    const int64_t n = n_tok * k;
    if (n <= 0 || n > CAP || n_tok > strata::kernels::kWindowMaxT || k != (int) strata::core::kCompiledGeometry.n_expert_used || layer < 0 ||
        (size_t) layer >= layers_present_.size() || device_ < 0) {
        err = "CUDA" + std::to_string(device_) + " experts: invalid layer, routing width or window size";
        return false;
    }
    std::fill(owned_.begin(), owned_.begin() + n, 0);
    group_id_.clear(); ptr_.clear(); start_.clear(); dst_.clear(); tok_.clear(); original_row_.clear();
    if (!layers_present_[(size_t) layer]) return true;
    std::fill(group_of_.begin(), group_of_.begin() + n, -1);
    for (int64_t i = 0; i < n; ++i) {
        const int32_t e = ids[i];
        if ((kind && kind[i] != -1 && !(q8s_slice_ > 0 && kind[i] == 2)) || e < 0 || e >= n_expert_ ||
            (primary_res && primary_res[(size_t) layer * (size_t) n_expert_ + (size_t) e] >= 0)) continue;
        const int32_t slot = cache_.slot_of(layer, e);
        if (slot < 0) continue;
        int32_t group = -1;
        for (size_t g = 0; g < group_id_.size(); ++g)
            if (group_id_[g] == e) { group = (int32_t) g; break; }
        // HomeAI patch 0009: STRATA_REMOTE_MAX_GROUPS=N - this helper takes at most N distinct experts of a layer launch; the rest stay
        // with the CPU pool (which holds every expert in RAM and is otherwise idle when the helpers are full), so the layer waits less for the helper.
        static const int max_groups = [] { const char* v = std::getenv("STRATA_REMOTE_MAX_GROUPS"); return v ? std::atoi(v) : 0; }();
        if (group < 0 && max_groups > 0 && (int) group_id_.size() >= max_groups) continue;
        owned_[(size_t) i] = 1;
        if (group < 0) {
            group = (int32_t) group_id_.size();
            group_id_.push_back(e);
            ptr_.push_back((unsigned long long) cache_.device_slot(slot));
        }
        group_of_[(size_t) i] = group;
        ++computed_;
    }
    if (group_id_.empty()) return true;
    for (size_t g = 0; g < group_id_.size(); ++g) {
        start_.push_back((int32_t) dst_.size());
        for (int64_t i = 0; i < n; ++i) if (group_of_[(size_t) i] == (int32_t) g) {
            // The grouped kernels read the activation from `tok`, so their
            // output row can instead be packed densely for the USB4 return.
            original_row_.push_back((int32_t) i);
            dst_.push_back((int32_t) dst_.size());
            tok_.push_back((int32_t) (i / k));
        }
    }
    start_.push_back((int32_t) dst_.size());
    // Private pinned buffers survive until this GPU has consumed them. The CPU
    // pool can write other output rows without a cross-device race.
    std::memcpy(h_x_, x, (size_t) n_tok * H * sizeof(float));
    auto* meta = (RemoteMeta*) h_meta_;
    std::memcpy(meta->ptr, ptr_.data(), ptr_.size() * sizeof(ptr_[0]));
    std::memcpy(meta->start, start_.data(), start_.size() * sizeof(start_[0]));
    std::memcpy(meta->dst, dst_.data(), dst_.size() * sizeof(dst_[0]));
    std::memcpy(meta->tok, tok_.data(), tok_.size() * sizeof(tok_[0]));
    meta->count = (int32_t) group_id_.size();
    const bool reduce = remote_opt_ && remote_opt_->active();
    if (reduce) remote_opt_->prepare(*this, meta + 1);
    groups_ = (int32_t) group_id_.size();
    // HomeAI patch 0014: STRATA_REMOTE_PAR=1 - everything below (the CUDA calls of this launch) runs on the helper's own spinning thread, so four
    // helpers are staged side by side instead of one after the other (each launch is ~11 us of driver calls; staged in a row, the last helper
    // starts ~33 us after the first, and the layer waits for the last).  finish() waits for the thread before it waits for the stream.
    static const bool par_on = [] { const char* v = std::getenv("STRATA_REMOTE_PAR"); return v && v[0] == '1'; }();
    std::string* errp = par_on ? &par_err_ : &err;
    auto launch_part = [=]() -> bool {
    std::string& err = *errp;
    DeviceScope scope(device_);
    if (!scope.ok) { err = scope.error(device_); return false; }
    const cudaStream_t s = stream_;
    // HomeAI diagnostic (patch 0005): STRATA_REMOTE_PROF=1 waits for the stream after every stage of a helper launch and prints where the time goes
    // (measurement only: the waits serialise the helper, so the run itself is slower).
    static const bool prof = [] { const char* v = std::getenv("STRATA_REMOTE_PROF"); return v && v[0] == '1'; }();
    static double prof_ms[16][5] = {};
    static long long prof_n[16] = {}, prof_groups[16] = {}, prof_entries[16] = {};
    auto prof_t = std::chrono::steady_clock::now();
    auto prof_mark = [&](int stage) {
        if (!prof) return;
        cudaStreamSynchronize(s);
        const auto now = std::chrono::steady_clock::now();
        prof_ms[device_ & 15][stage] += std::chrono::duration<double, std::milli>(now - prof_t).count();
        prof_t = now;
    };
    const bool staged =
        (zero_copy_ || check(cudaMemcpyAsync(d_x_, h_x_, (size_t) n_tok * H * sizeof(float), cudaMemcpyHostToDevice, s), "copy input", err, device_)) &&
        check(cudaMemcpyAsync(d_meta_, h_meta_, sizeof(RemoteMeta) + (reduce ? remote_opt_->metadata_bytes() : 0),
                              cudaMemcpyHostToDevice, s), "copy group metadata", err, device_);
    if (!staged) return false;
    prof_mark(0);
    const auto& lay = strata::kernels::cpu::expert_layout();
    if (lay.native) {
        const auto& fmt = lay.fmt[(size_t) layer];
        const float* xe = zero_copy_ ? z_x_ : d_x_;
        if (fmt.had_gu) {   // APR: Hadamard-folded gate/up take H (s * x)
            strata::kernels::hadamard_rows(xe, d_xr_, n_tok, H, fmt.had_block, d_sx_, s);
            xe = d_xr_;
        }
        strata::kernels::quantize_q8_1_rows(xe, n_tok, H, d_q8_, s);
        prof_mark(1);
        auto L = strata::kernels::native_expert_layout(fmt.gu_type, fmt.d_type, fmt.n_embd, fmt.n_ff);
        if (fmt.had_d) { L.had_block = fmt.had_block; L.d_signs = d_sh_; }
        if (q8p_mode())
            pl_grouped(d_ptr_, d_start_, d_count_, d_dst_, d_tok_, groups_, d_q8_, d_scratch_, zero_copy_ && !reduce ? z_out_ : d_out_, s,
                                                q8s_slice_ >= 0 ? 512 / q8s_slices() : 512);
        else
        strata::kernels::native_expert_grouped(L, d_ptr_, d_start_, d_count_, d_dst_, d_tok_,
                                               groups_, (int64_t) dst_.size(), d_q8_, d_scratch_, zero_copy_ && !reduce ? z_out_ : d_out_, s);
    } else {
        strata::kernels::quantize_q8_0_scaled(zero_copy_ ? z_x_ : d_x_, d_q8_, d_scales_, n_tok * H, s);
        strata::kernels::moe_grouped_s2_window(d_ptr_, d_start_, d_count_, d_dst_, d_tok_,
                                               groups_, (int64_t) dst_.size(), d_q8_, d_scales_, d_scratch_, zero_copy_ && !reduce ? z_out_ : d_out_, s,
                                               (int) n_tok);
    }
    prof_mark(2);
    const uint64_t compact_bytes = (uint64_t) (reduce ? n_tok : dst_.size()) * H * sizeof(float);
    if (reduce) {
        if (!remote_opt_->reduce(*this, (RemoteMeta*) d_meta_ + 1, err)) return false;
    } else if (!zero_copy_ && !check(cudaMemcpyAsync(h_out_, d_out_, (size_t) compact_bytes, cudaMemcpyDeviceToHost, s),
               "copy results", err, device_)) return false;
    prof_mark(3);
    if (prof) {
        const int d = device_ & 15;
        ++prof_n[d]; prof_groups[d] += groups_; prof_entries[d] += (long long) dst_.size();
        if (prof_n[d] % 2000 == 0)
            std::fprintf(stderr, "strata remote prof: CUDA%d %lld launches, per launch: %.1f experts, %.1f entries; ms: stage copies %.3f, quantize %.3f, expert kernels %.3f, result copy %.3f\n",
                         device_, prof_n[d], (double) prof_groups[d] / prof_n[d], (double) prof_entries[d] / prof_n[d], prof_ms[d][0] / prof_n[d], prof_ms[d][1] / prof_n[d],
                         prof_ms[d][2] / prof_n[d], prof_ms[d][3] / prof_n[d]);
    }
    {   // patch 0016: keep the die looking busy between launches (one small kernel at a time on its own low-priority stream)
        static const int warm_iters = [] { const char* v = std::getenv("STRATA_REMOTE_KEEPWARM"); return v ? std::atoi(v) : 0; }();
        if (warm_iters > 0) {
            if (warm_stream_ == nullptr) {
                int lo = 0, hi = 0;
                cudaDeviceGetStreamPriorityRange(&lo, &hi);
                if (cudaStreamCreateWithPriority(&warm_stream_, cudaStreamNonBlocking, lo) != cudaSuccess || cudaMalloc((void**) &d_warm_sink_, sizeof(unsigned)) != cudaSuccess) {
                    warm_stream_ = nullptr;
                    (void) cudaGetLastError();
                }
            }
            if (warm_stream_ != nullptr && cudaStreamQuery(warm_stream_) == cudaSuccess) strata::kernels::q8p_spin(warm_iters, d_warm_sink_, warm_stream_);
            (void) cudaGetLastError();
        }
    }
    ++launched_layers_;
    returned_bytes_ += compact_bytes;
    full_row_bytes_ += (uint64_t) n * H * sizeof(float);
    return true;
    };   // launch_part
    if (!par_on) return launch_part();
    par_post(std::move(launch_part));
    return true;
}

void RemoteExperts::par_post(std::function<bool()> job) {
    if (!par_thread_.joinable())
        par_thread_ = std::thread([this] {
#if defined(__linux__)
            // The engine pins its host thread to one logical CPU and a new thread inherits that mask: four spinning threads on the host's CPU cost
            // 8x decode speed (s3-21: 108 -> 12.9 tok/s).  Each helper thread gets its own logical CPU instead: by default the SMT siblings of the
            // first pool cores (16 + device; STRATA_REMOTE_PAR_CPU0 sets the first one).
            {
                static const int cpu0 = [] { const char* v = std::getenv("STRATA_REMOTE_PAR_CPU0"); return v ? std::atoi(v) : 16; }();
                cpu_set_t set;
                CPU_ZERO(&set);
                CPU_SET((unsigned) (cpu0 + device_), &set);
                (void) pthread_setaffinity_np(pthread_self(), sizeof(set), &set);
            }
#endif
            auto last = std::chrono::steady_clock::now();
            for (;;) {
                if (par_state_.load(std::memory_order_acquire) == 1) {
                    par_ok_ = par_job_();
                    par_state_.store(2, std::memory_order_release);
                    last = std::chrono::steady_clock::now();
                    continue;
                }
                if (par_quit_.load(std::memory_order_relaxed)) return;
                // spin while launches keep coming (decode: one every ~0.7 ms); sleep in steps once the helper has been idle for 2 ms (prompt reading, no request)
                if (std::chrono::steady_clock::now() - last > std::chrono::milliseconds(2)) std::this_thread::sleep_for(std::chrono::microseconds(50));
                else _mm_pause();
            }
        });
    par_job_ = std::move(job);
    par_state_.store(1, std::memory_order_release);
}

// ---- HomeAI patch 0012: prompt reading on the helpers -------------------------------------------------------------------------------
bool RemoteExperts::pf_batch(int64_t layer, const float* x_host, int n_tok, bool upload_x, const int32_t* experts, const int32_t* start, int n_groups,
                             const int32_t* tok, int n_entries, float* out_host, std::string& err) {
    if (q8s_slice_ < 0 || n_groups <= 0 || n_groups > kPfGroups || n_entries <= 0 || n_entries > kPfEnt || n_tok > kPfTok) {
        err = "prefill helper share: batch outside its limits";
        return false;
    }
    DeviceScope scope(device_);
    if (!scope.ok) { err = scope.error(device_); return false; }
    struct Meta { unsigned long long ptr[kPfGroups]; int32_t start[kPfGroups + 1]; int32_t count; int32_t dst[kPfEnt]; int32_t tok[kPfEnt]; };
    const int ffs = 512 / q8s_slices();
    if (d_pf_out_ == nullptr) {
        const bool ok =
            check(cudaMalloc((void**) &d_pf_x_, (size_t) kPfTok * H * sizeof(float)), "prefill share input", err, device_) &&
            check(cudaMalloc((void**) &d_pf_q8_, (size_t) kPfTok * (H / 32) * 36), "prefill share activations", err, device_) &&
            check(cudaMalloc((void**) &d_pf_hq_, (size_t) kPfEnt * (ffs / 32) * 36), "prefill share intermediates", err, device_) &&
            check(cudaMalloc(&d_pf_meta_, sizeof(Meta)), "prefill share metadata", err, device_) &&
            check(cudaHostAlloc(&h_pf_meta_, sizeof(Meta), cudaHostAllocPortable), "prefill share metadata staging", err, device_) &&
            check(cudaMalloc((void**) &d_pf_out_, (size_t) kPfEnt * H * sizeof(float)), "prefill share rows", err, device_);
        if (!ok) { d_pf_out_ = nullptr; return false; }
    }
    auto* hm = (Meta*) h_pf_meta_;
    for (int g = 0; g < n_groups; ++g) {
        const int32_t slot = cache_.slot_of(layer, experts[g]);
        if (slot < 0) { err = "prefill helper share: an expert the helper does not hold"; return false; }
        hm->ptr[g] = (unsigned long long) cache_.device_slot(slot);
        hm->start[g] = start[g];
    }
    hm->start[n_groups] = start[n_groups];
    hm->count = n_groups;
    for (int i = 0; i < n_entries; ++i) { hm->dst[i] = i; hm->tok[i] = tok[i]; }
    const cudaStream_t s = stream_;
    auto* dm = (Meta*) d_pf_meta_;
    if (upload_x) {
        if (!check(cudaMemcpyAsync(d_pf_x_, x_host, (size_t) n_tok * H * sizeof(float), cudaMemcpyHostToDevice, s), "prefill share input copy", err, device_)) return false;
        strata::kernels::quantize_q8_1_rows(d_pf_x_, n_tok, H, d_pf_q8_, s);
    }
    if (!check(cudaMemcpyAsync(d_pf_meta_, h_pf_meta_, sizeof(Meta), cudaMemcpyHostToDevice, s), "prefill share metadata copy", err, device_)) return false;
    pl_grouped(dm->ptr, dm->start, &dm->count, dm->dst, dm->tok, n_groups, d_pf_q8_, d_pf_hq_, d_pf_out_, s, ffs);
    return check(cudaMemcpyAsync(out_host, d_pf_out_, (size_t) n_entries * H * sizeof(float), cudaMemcpyDeviceToHost, s), "prefill share rows copy", err, device_);
}

bool RemoteExperts::pf_wait(std::string& err) {
    DeviceScope scope(device_);
    if (!scope.ok) { err = scope.error(device_); return false; }
    return check(cudaStreamSynchronize(stream_), "prefill share wait", err, device_);
}

namespace {
// The prompt path's helper share (pf_helper_share.hpp): jobs are whole experts with their tokens of the chunk; batches of up to kPfEnt entries run on
// every helper at once (each its slice), and the partial rows are added into the jobs' rows.
bool q8s_pf_run(int64_t layer, const float* x, int64_t T, const strata::core::PfHelperJob* jobs, int n, std::string& err) {
    const int nh = (int) q8s_helpers.size();
    if (nh == 0 || nh != q8s_slices() || n <= 0) { err = "prefill helper share: no sliced helpers"; return false; }
    static float* h_x = nullptr;                       // the needed tokens' activations, compacted (pinned)
    static std::vector<float*> h_out;                  // one pinned row buffer per helper
    static std::mutex mu;
    std::lock_guard<std::mutex> lock(mu);
    if (h_x == nullptr) {
        if (cudaHostAlloc((void**) &h_x, (size_t) RemoteExperts::kPfTok * H * sizeof(float), cudaHostAllocPortable) != cudaSuccess) { h_x = nullptr; err = "prefill helper share: pinned input"; return false; }
        h_out.assign((size_t) nh, nullptr);
        for (int d = 0; d < nh; ++d)
            if (cudaHostAlloc((void**) &h_out[(size_t) d], (size_t) RemoteExperts::kPfEnt * H * sizeof(float), cudaHostAllocPortable) != cudaSuccess) { err = "prefill helper share: pinned rows"; return false; }
    }
    if (T > RemoteExperts::kPfTok) { err = "prefill helper share: chunk too long"; return false; }
    // STRATA_PF_HELPER_PROF=1: where a call spends its time (printed every 100 calls)
    static const bool pf_prof = [] { const char* v = std::getenv("STRATA_PF_HELPER_PROF"); return v && v[0] == '1'; }();
    static double pp_ms[4] = {};
    static long long pp_calls = 0, pp_entries = 0, pp_groups = 0, pp_batches = 0, pp_tok = 0;
    auto pp_t = std::chrono::steady_clock::now();
    auto pp_mark = [&](int k) { if (!pf_prof) return; const auto now = std::chrono::steady_clock::now(); pp_ms[k] += std::chrono::duration<double, std::milli>(now - pp_t).count(); pp_t = now; };
    std::vector<int32_t> ci((size_t) T, -1);
    int n_need = 0;
    for (int j = 0; j < n; ++j)
        for (int r = 0; r < jobs[j].nt; ++r) {
            const int32_t t = jobs[j].toks[r];
            if (ci[(size_t) t] < 0) { ci[(size_t) t] = n_need; std::memcpy(h_x + (size_t) n_need * H, x + (size_t) t * H, (size_t) H * sizeof(float)); ++n_need; }
        }
    pp_mark(0);
    if (pf_prof) { ++pp_calls; pp_tok += n_need; pp_groups += n; for (int j = 0; j < n; ++j) pp_entries += jobs[j].nt; }
    std::vector<int32_t> experts, start, tok;
    bool first = true;
    int carry_r0 = 0;   // rows of jobs[j0] already sent (an expert wider than a batch)
    for (int j0 = 0; j0 < n;) {
        experts.clear(); start.clear(); tok.clear();
        int j1 = j0;
        // (an expert with more tokens than a batch holds is split over batches by its rows)
        struct Part { int job, r0, nr; };
        std::vector<Part> parts;
        int ne = 0;
        while (j1 < n && (int) experts.size() < RemoteExperts::kPfGroups && ne < RemoteExperts::kPfEnt) {
            const int left = jobs[j1].nt - carry_r0;
            const int nr = std::min(left, RemoteExperts::kPfEnt - ne);
            experts.push_back(jobs[j1].expert);
            start.push_back(ne);
            for (int r = 0; r < nr; ++r) tok.push_back(ci[(size_t) jobs[j1].toks[carry_r0 + r]]);
            parts.push_back({j1, carry_r0, nr});
            ne += nr;
            if (nr == left) { ++j1; carry_r0 = 0; } else { carry_r0 += nr; break; }
        }
        start.push_back(ne);
        for (int d = 0; d < nh; ++d)
            if (!q8s_helpers[(size_t) d]->pf_batch(layer, h_x, n_need, first, experts.data(), start.data(), (int) experts.size(), tok.data(), ne, h_out[(size_t) d], err)) return false;
        pp_mark(1);
        for (int d = 0; d < nh; ++d)
            if (!q8s_helpers[(size_t) d]->pf_wait(err)) return false;
        pp_mark(2);
        if (pf_prof) ++pp_batches;
        // add the helpers' partial rows into the jobs' rows (a few threads: this is tens of MB per batch)
        const int nthr = 8;
        std::vector<std::future<void>> fs;
        for (int th = 0; th < nthr; ++th)
            fs.push_back(std::async(std::launch::async, [&, th] {
                int i = 0;
                for (const Part& p : parts)
                    for (int r = 0; r < p.nr; ++r, ++i) {
                        if (i % nthr != th) continue;
                        float* o = jobs[p.job].out + (size_t) (p.r0 + r) * H;
                        const float* a = h_out[0] + (size_t) i * H;
                        if (nh == 4) {
                            const float* b = h_out[1] + (size_t) i * H; const float* c = h_out[2] + (size_t) i * H; const float* e = h_out[3] + (size_t) i * H;
                            for (int64_t k = 0; k < H; ++k) o[k] = (a[k] + b[k]) + (c[k] + e[k]);
                        } else {
                            for (int64_t k = 0; k < H; ++k) o[k] = a[k];
                            for (int d = 1; d < nh; ++d) { const float* b = h_out[(size_t) d] + (size_t) i * H; for (int64_t k = 0; k < H; ++k) o[k] += b[k]; }
                        }
                    }
            }));
        for (auto& f : fs) f.get();
        pp_mark(3);
        first = false;
        j0 = j1;
    }
    if (pf_prof && pp_calls % 100 == 0)
        std::fprintf(stderr, "strata pf helper prof: %lld calls, per call: %.0f experts, %.0f entries, %.0f tokens, %.2f batches; ms: compact x %.2f, stage+launch %.2f, wait for the helpers %.2f, add rows %.2f\n",
                     pp_calls, (double) pp_groups / pp_calls, (double) pp_entries / pp_calls, (double) pp_tok / pp_calls, (double) pp_batches / pp_calls,
                     pp_ms[0] / pp_calls, pp_ms[1] / pp_calls, pp_ms[2] / pp_calls, pp_ms[3] / pp_calls);
    return true;
}
}  // namespace

bool RemoteExperts::finish(float* out, std::string& err) {
    if (ipc_) return ipc_finish(out, err);
    if (group_id_.empty()) return true;
    if (par_state_.load(std::memory_order_acquire) != 0) {   // patch 0014: this launch was staged on the helper's thread
        while (par_state_.load(std::memory_order_acquire) != 2) _mm_pause();
        par_state_.store(0, std::memory_order_release);
        if (!par_ok_) { err = par_err_; return false; }
    }
    DeviceScope scope(device_);
    if (!scope.ok) { err = scope.error(device_); return false; }
    const auto w0 = std::chrono::steady_clock::now();
    // Spin on the stream like PeerExperts::finish instead of the blocking sync: the layer waits for this helper
    // on the CPU pool's critical path, and a blocking sync's wake-up costs more than the helper's small batch
    // takes - on HIP especially, where the CUDA branch's cudaInitDevice(ScheduleSpin) does not exist and the
    // device keeps its default policy.  STRATA_REMOTE_SPIN=0 keeps the blocking sync (the same switch the CUDA
    // branch reads).
#if defined(STRATA_USE_HIP)   // HIP only: the CUDA branch's cudaInitDevice(ScheduleSpin) already makes the sync spin
    static const bool spin = [] {
        const char* v = std::getenv("STRATA_REMOTE_SPIN");
        return !(v != nullptr && v[0] == '0');
    }();
    if (spin) {
        cudaError_t e;
        while ((e = cudaStreamQuery(stream_)) == cudaErrorNotReady) {
        }
        if (!check(e, "finish", err, device_)) return false;
    } else if (!check(cudaStreamSynchronize(stream_), "finish", err, device_)) {
        return false;
    }
#else
    if (!check(cudaStreamSynchronize(stream_), "finish", err, device_)) return false;
#endif
    ms_wait_ += std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - w0).count();
    if (remote_opt_ && remote_opt_->active()) { remote_opt_->accumulate(*this); return true; }
    if (q8s_slice_ > 0) {   // patch 0010: a later slice adds its partial rows to slice 0's
        for (size_t i = 0; i < original_row_.size(); ++i) {
            float* o = out + (size_t) original_row_[i] * H;
            const float* p = h_out_ + i * H;
            for (int64_t c = 0; c < H; ++c) o[c] += p[c];
        }
        return true;
    }
    for (size_t i = 0; i < original_row_.size(); ++i)
        std::memcpy(out + (size_t) original_row_[i] * H, h_out_ + i * H, (size_t) H * sizeof(float));
    return true;
}

// ---- HomeAI patch 0015: planar / sliced slots as the prompt path's weight source ------------------------------------------------------------
bool RemoteExperts::planar() const { return !ripc::client_tag() && planar_kind() == 8; }   // (patch 0017: only Q8 has the un-layout kernel)

bool RemoteExperts::un_queue(const int32_t* layers, const int32_t* experts, uint8_t* const* dst, int n, std::string& err) {
    un_n_ = 0;
    if (device_ < 0 || read_stream_ == nullptr || n <= 0 || n > kUn) { err = "helper weight source: batch outside its limits"; return false; }
    DeviceScope scope(device_);
    if (!scope.ok) { err = scope.error(device_); return false; }
    const int ns = q8s_slice_ >= 0 ? q8s_slices() : 1, ffs = 512 / ns, sl = q8s_slice_ >= 0 ? q8s_slice_ : 0;
    const size_t slot_b = strata::kernels::q8p_slot_bytes(ns);
    const size_t gate_b = (size_t) ffs * 2176, down_b = (size_t) 2048 * (ffs / 32) * 34;
    if (d_un_ == nullptr) {
        const bool ok = check(cudaMalloc((void**) &d_un_, (size_t) kUn * slot_b), "weight source image", err, device_) &&
                        check(cudaMalloc(&d_un_ptr_, (size_t) kUn * 8), "weight source pointers", err, device_) &&
                        check(cudaHostAlloc(&h_un_ptr_, (size_t) kUn * 8, cudaHostAllocPortable), "weight source pointer staging", err, device_) &&
                        check(cudaHostAlloc((void**) &h_un_down_, (size_t) kUn * down_b, cudaHostAllocPortable), "weight source down staging", err, device_);
        if (!ok) { d_un_ = nullptr; return false; }
    }
    auto* hp = (unsigned long long*) h_un_ptr_;
    for (int i = 0; i < n; ++i) {
        const int32_t slot = cache_.slot_of(layers[i], experts[i]);
        if (slot < 0) { err = "helper weight source: an expert the helper does not hold"; return false; }
        hp[i] = (unsigned long long) cache_.device_slot(slot);
    }
    const auto L = strata::kernels::native_expert_layout(8, 8, 2048, 512);
    const cudaStream_t s = read_stream_;
    if (!check(cudaMemcpyAsync(d_un_ptr_, h_un_ptr_, (size_t) n * 8, cudaMemcpyHostToDevice, s), "weight source pointers copy", err, device_)) return false;
    strata::kernels::q8p_unlayout((const unsigned long long*) d_un_ptr_, n, d_un_, s, ffs);
    for (int i = 0; i < n; ++i) {
        const uint8_t* img = d_un_ + (size_t) i * slot_b;
        const bool ok = check(cudaMemcpyAsync(dst[i] + (size_t) sl * gate_b, img, gate_b, cudaMemcpyDeviceToHost, s), "weight source gate rows", err, device_) &&
                        check(cudaMemcpyAsync(dst[i] + L.up_off + (size_t) sl * gate_b, img + gate_b, gate_b, cudaMemcpyDeviceToHost, s), "weight source up rows", err, device_) &&
                        check(cudaMemcpyAsync(h_un_down_ + (size_t) i * down_b, img + 2 * gate_b, down_b, cudaMemcpyDeviceToHost, s), "weight source down blocks", err, device_);
        if (!ok) { cudaStreamSynchronize(s); return false; }
    }
    un_n_ = n;
    return true;
}

bool RemoteExperts::un_finish(const int32_t*, uint8_t* const* dst, int n, std::string& err) {
    if (un_n_ != n) { err = "helper weight source: nothing queued"; return false; }
    DeviceScope scope(device_);
    if (!scope.ok) { err = scope.error(device_); return false; }
    if (!check(cudaStreamSynchronize(read_stream_), "weight source wait", err, device_)) return false;
    const int ns = q8s_slice_ >= 0 ? q8s_slices() : 1, ffs = 512 / ns, sl = q8s_slice_ >= 0 ? q8s_slice_ : 0;
    const size_t piece = (size_t) (ffs / 32) * 34, down_b = (size_t) 2048 * piece, at = (size_t) sl * piece;
    const auto L = strata::kernels::native_expert_layout(8, 8, 2048, 512);
    for (int i = 0; i < n; ++i) {   // this slice's blocks of every down row, to their place in the row (544 bytes a row)
        const uint8_t* src = h_un_down_ + (size_t) i * down_b;
        uint8_t* d = dst[i] + L.down_off + at;
        if (ns == 1) { std::memcpy(d, src, down_b); continue; }
        for (int r = 0; r < 2048; ++r) std::memcpy(d + (size_t) r * 544, src + (size_t) r * piece, piece);
    }
    un_n_ = 0;
    return true;
}

namespace {
// Serve `n` blobs from the planar / sliced helpers into dst (GGUF bytes); got[i] = 1 where it worked.  Sliced: every helper adds its part.
void planar_source_copy(const std::vector<RemoteExperts*>& helpers, const int32_t* layers, const int32_t* experts, uint8_t* const* dst, size_t n, uint8_t* got,
                        std::string& err) {
    std::fill(got, got + n, 0);
    if (helpers.empty()) return;
    const bool sliced = q8s_slices() > 0;
    std::vector<int32_t> bl, be;
    std::vector<uint8_t*> bd;
    std::vector<size_t> bi;
    auto flush = [&](RemoteExperts* only) {
        if (bl.empty()) return;
        bool ok = true;
        if (sliced) {
            for (RemoteExperts* h : helpers) ok = ok && h->un_queue(bl.data(), be.data(), bd.data(), (int) bl.size(), err);
            for (RemoteExperts* h : helpers) ok = h->un_finish(bl.data(), bd.data(), (int) bl.size(), err) && ok;
        } else {
            ok = only->un_queue(bl.data(), be.data(), bd.data(), (int) bl.size(), err) && only->un_finish(bl.data(), bd.data(), (int) bl.size(), err);
        }
        if (ok) for (size_t i : bi) got[i] = 1;
        bl.clear(); be.clear(); bd.clear(); bi.clear();
    };
    if (sliced) {
        for (size_t i = 0; i < n; ++i) {
            if (dst[i] == nullptr || !helpers[0]->holds(layers[i], experts[i])) continue;
            bl.push_back(layers[i]); be.push_back(experts[i]); bd.push_back(dst[i]); bi.push_back(i);
            if ((int) bl.size() == RemoteExperts::kUn) flush(nullptr);
        }
        flush(nullptr);
    } else {
        for (RemoteExperts* h : helpers) {
            for (size_t i = 0; i < n; ++i) {
                if (dst[i] == nullptr || got[i] || !h->holds(layers[i], experts[i])) continue;
                bl.push_back(layers[i]); be.push_back(experts[i]); bd.push_back(dst[i]); bi.push_back(i);
                if ((int) bl.size() == RemoteExperts::kUn) flush(h);
            }
            flush(h);
        }
    }
}
}  // namespace

bool RemoteExperts::copy_cached_blobs(const int32_t* layers, const int32_t* experts, uint8_t* const* dst,
                                      size_t n, uint8_t* hit, std::string& err) {
    std::fill(hit, hit + n, 0);
    if (device_ < 0 || read_stream_ == nullptr || n == 0) return true;
    const auto& lay = strata::kernels::cpu::expert_layout();
    DeviceScope scope(device_);
    if (!scope.ok) { err = scope.error(device_); return false; }
    std::lock_guard<std::mutex> lock(read_mu_);
    bool queued = false;
    for (size_t i = 0; i < n; ++i) {
        if (dst[i] == nullptr) continue;
        const int32_t slot = cache_.slot_of(layers[i], experts[i]);
        if (slot < 0) continue;
#if defined(STRATA_HAVE_Q4S)
        const size_t bytes = (size_t) lay.blob_bytes(layers[i], experts[i]);
#else
        const size_t bytes = (size_t) lay.blob_bytes(layers[i]);
#endif
        if (!check(cudaMemcpyAsync(dst[i], cache_.device_slot(slot), bytes, cudaMemcpyDeviceToHost, read_stream_),
                   "cache read", err, device_)) {
            // Nothing may still be writing a caller's buffer when this returns.  If the drain succeeds, the
            // hits queued before the failure are complete and the caller may keep them; if it does not,
            // forget every hit and let the caller refill all of them from its fallback.
            if (cudaStreamSynchronize(read_stream_) != cudaSuccess) std::fill(hit, hit + n, 0);
            return false;
        }
        hit[i] = 1;
        queued = true;
    }
    if (queued && !check(cudaStreamSynchronize(read_stream_), "cache read wait", err, device_)) {
        std::fill(hit, hit + n, 0);   // a failed wait means no copied buffer may be trusted
        return false;
    }
    return true;
}

bool RemotePrefillSource::copy_blob(int64_t layer, int64_t expert, uint8_t* dst) {
    if (dst != nullptr && !helpers_.empty() && helpers_[0]->planar() && from_helper(layer, expert)) {   // patch 0015
        const int32_t l = (int32_t) layer, e = (int32_t) expert;
        uint8_t* d = dst;
        uint8_t got = 0;
        std::string err;
        planar_source_copy(helpers_, &l, &e, &d, 1, &got, err);
        if (got) {
            helper_blobs_.fetch_add(1, std::memory_order_relaxed);
            helper_bytes_.fetch_add(strata::kernels::cpu::expert_layout().blob_bytes(layer), std::memory_order_relaxed);
            return true;
        }
        warn(err);
        return fallback_.copy_blob(layer, expert, dst);
    }
    if (dst != nullptr && from_helper(layer, expert)) {
        const int32_t l = (int32_t) layer, e = (int32_t) expert;
        uint8_t* d = dst;
        std::string err;
        for (RemoteExperts* h : helpers_) {
            uint8_t got = 0;
            const bool ok = h->copy_cached_blobs(&l, &e, &d, 1, &got, err);
            if (got) {
                helper_blobs_.fetch_add(1, std::memory_order_relaxed);
#if defined(STRATA_HAVE_Q4S)
                helper_bytes_.fetch_add(strata::kernels::cpu::expert_layout().blob_bytes(layer, expert),
#else
                helper_bytes_.fetch_add(strata::kernels::cpu::expert_layout().blob_bytes(layer),
#endif
                                        std::memory_order_relaxed);
                return true;
            }
            if (!ok) break;
        }
        warn(err);
    }
    return fallback_.copy_blob(layer, expert, dst);
}

bool RemotePrefillSource::copy_blobs(const int32_t* layers, const int32_t* experts, uint8_t* const* dst, size_t n) {
    if (helpers_.empty() || n == 0) return fallback_.copy_blobs(layers, experts, dst, n);
    if (helpers_[0]->planar()) {   // patch 0015: planar / sliced slots are un-laid-out on the dies; what they do not serve comes from the fallback
        static std::mutex mu;
        std::lock_guard<std::mutex> lock(mu);
        std::vector<uint8_t> got(n, 0);
        std::string err;
        planar_source_copy(helpers_, layers, experts, dst, n, got.data(), err);
        if (!err.empty()) warn(err);
        std::vector<int32_t> ml, me;
        std::vector<uint8_t*> md;
        uint64_t blobs = 0, bytes = 0;
        for (size_t i = 0; i < n; ++i) {
            if (got[i]) { ++blobs; bytes += strata::kernels::cpu::expert_layout().blob_bytes(layers[i]); }
            else { ml.push_back(layers[i]); me.push_back(experts[i]); md.push_back(dst[i]); }
        }
        helper_blobs_.fetch_add(blobs, std::memory_order_relaxed);
        helper_bytes_.fetch_add(bytes, std::memory_order_relaxed);
        return ml.empty() ? true : fallback_.copy_blobs(ml.data(), me.data(), md.data(), ml.size());
    }
    thread_local std::vector<int32_t> hl, he;
    thread_local std::vector<uint8_t*> hd;
    thread_local std::vector<size_t> idx;
    thread_local std::vector<uint8_t> got;
    thread_local std::vector<uint8_t> served;
    thread_local std::vector<int32_t> ml, me;
    thread_local std::vector<uint8_t*> md;
    thread_local std::vector<int> which;
    which.assign(n, -1);
    served.assign(n, 0);
    for (size_t i = 0; i < n; ++i) {
        if (dst[i] == nullptr) continue;
        for (size_t k = 0; k < helpers_.size(); ++k)
            if (helpers_[k]->holds(layers[i], experts[i])) { which[i] = (int) k; break; }
    }
    // One stream batch per helper, so several hits pay one wait; the misses go to the file source in one
    // call, which keeps its own batched-read merging for them.
    uint64_t blobs = 0, bytes = 0;
    const auto& lay = strata::kernels::cpu::expert_layout();
    for (size_t k = 0; k < helpers_.size(); ++k) {
        hl.clear(); he.clear(); hd.clear(); idx.clear();
        for (size_t i = 0; i < n; ++i)
            if (which[i] == (int) k) {
                hl.push_back(layers[i]); he.push_back(experts[i]); hd.push_back(dst[i]); idx.push_back(i);
            }
        if (hl.empty()) continue;
        got.assign(hl.size(), 0);
        std::string err;
        if (!helpers_[k]->copy_cached_blobs(hl.data(), he.data(), hd.data(), hl.size(), got.data(), err)) warn(err);
        for (size_t j = 0; j < got.size(); ++j)
            if (got[j]) {
                served[idx[j]] = 1;
                ++blobs;
#if defined(STRATA_HAVE_Q4S)
                bytes += lay.blob_bytes(hl[j], he[j]);
#else
                bytes += lay.blob_bytes(hl[j]);
#endif
            }
    }
    if (blobs != 0) {
        helper_blobs_.fetch_add(blobs, std::memory_order_relaxed);
        helper_bytes_.fetch_add(bytes, std::memory_order_relaxed);
    }
    ml.clear(); me.clear(); md.clear();
    for (size_t i = 0; i < n; ++i)
        if (!served[i]) { ml.push_back(layers[i]); me.push_back(experts[i]); md.push_back(dst[i]); }
    if (ml.empty()) return true;
    return fallback_.copy_blobs(ml.data(), me.data(), md.data(), ml.size());
}

void RemotePrefillSource::warn(const std::string& err) {
    if (err.empty() || warned_.exchange(true)) return;
    std::fprintf(stderr, "prefill: a helper cache read failed (%s); the file source fills that blob instead\n",
                 err.c_str());
}
} // namespace strata::core

#include "remote_ipc.inc"   // HomeAI patch 0021
