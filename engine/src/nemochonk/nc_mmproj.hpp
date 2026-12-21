// engine/src/nemochonk/nc_mmproj.hpp - Native Pixtral vision encoder (mmproj tensors in a GGUF file) for NemoChonk.
#pragma once

#include "nc_gguf.hpp"

#include <cublas_v2.h>
#include <cuda_bf16.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <thread>
#include <vector>

#if defined(NC_MMPROJ_STB_IMPL) && !defined(STB_IMAGE_IMPLEMENTATION)
#define STB_IMAGE_IMPLEMENTATION
#define STBI_NO_FAILURE_STRINGS
#endif
#include "third_party/stb/stb_image.h"

namespace strata::nemochonk {

#ifdef __CUDACC__
__global__ void k_mmproj_softmax_rows(float* __restrict__ scores, int N, float scale) {
    const int row = blockIdx.x;
    float* r = scores + (int64_t)row * N;
    float mx = -1e30f;
    for (int j = threadIdx.x; j < N; j += blockDim.x) {
        float v = r[j] * scale;
        r[j] = v;
        if (v > mx) mx = v;
    }
    __shared__ float s_red[32];
    const int lane = threadIdx.x & 31;
    const int wid  = threadIdx.x >> 5;
    for (int off = 16; off > 0; off >>= 1) mx = fmaxf(mx, __shfl_xor_sync(0xFFFFFFFFu, mx, off));
    if (lane == 0) s_red[wid] = mx;
    __syncthreads();
    if (wid == 0) {
        float v = (threadIdx.x < (blockDim.x >> 5)) ? s_red[threadIdx.x] : -1e30f;
        for (int off = 16; off > 0; off >>= 1) v = fmaxf(v, __shfl_xor_sync(0xFFFFFFFFu, v, off));
        s_red[0] = v;
    }
    __syncthreads();
    const float row_max = s_red[0];
    __syncthreads();  // all threads must read row_max before s_red is reused for the sum

    float sum_e = 0.0f;
    for (int j = threadIdx.x; j < N; j += blockDim.x) {
        float e = __expf(r[j] - row_max);
        r[j] = e;
        sum_e += e;
    }
    for (int off = 16; off > 0; off >>= 1) sum_e += __shfl_xor_sync(0xFFFFFFFFu, sum_e, off);
    if (lane == 0) s_red[wid] = sum_e;
    __syncthreads();
    if (wid == 0) {
        float v = (threadIdx.x < (blockDim.x >> 5)) ? s_red[threadIdx.x] : 0.0f;
        for (int off = 16; off > 0; off >>= 1) v += __shfl_xor_sync(0xFFFFFFFFu, v, off);
        s_red[0] = v;
    }
    __syncthreads();
    const float inv_sum = 1.0f / fmaxf(s_red[0], 1e-12f);
    for (int j = threadIdx.x; j < N; j += blockDim.x) r[j] *= inv_sum;
}
#endif

struct NcMmprojConfig {
    std::string projector_type = "pixtral";
    int projection_dim = 3072;
    int image_size = 1540;
    int patch_size = 14;
    int hidden_size = 2048;
    int ffn_size = 6144;
    int block_count = 30;
    int head_count = 16;
    int spatial_merge_size = 2;
    float norm_eps = 1e-5f;
    float rope_freq_base = 10000.0f;
    bool use_silu = true;
    float image_mean[3] = {0.48145467f, 0.45782751f, 0.40821072f};
    float image_std[3]  = {0.26862955f, 0.26130259f, 0.27577710f};
};

inline bool parse_mmproj_config(const NcGgufDir& gguf, NcMmprojConfig& cfg, std::string& err) {
    auto get_i = [&](const char* k, int def) -> int {
        const auto* v = gguf.get_meta(k);
        return v ? (int)v->as_i64(def) : def;
    };
    auto get_f = [&](const char* k, float def) -> float {
        const auto* v = gguf.get_meta(k);
        return v ? (float)v->as_f64(def) : def;
    };
    const auto* arch = gguf.get_meta("general.architecture");
    if (!arch || arch->str != "clip") {
        err = "mmproj GGUF missing general.architecture='clip'";
        return false;
    }
    if (const auto* pt = gguf.get_meta("clip.projector_type")) {
        if (!pt->str.empty()) cfg.projector_type = pt->str;
    }
    cfg.projection_dim     = get_i("clip.vision.projection_dim", 3072);
    cfg.image_size         = get_i("clip.vision.preproc_image_size", get_i("clip.vision.image_size", 1540));
    cfg.patch_size         = get_i("clip.vision.patch_size", 14);
    cfg.hidden_size        = get_i("clip.vision.embedding_length", 2048);
    cfg.ffn_size           = get_i("clip.vision.feed_forward_length", 6144);
    cfg.block_count        = get_i("clip.vision.block_count", 30);
    cfg.head_count         = get_i("clip.vision.attention.head_count", 16);
    cfg.spatial_merge_size = get_i("clip.vision.spatial_merge_size", 2);
    cfg.norm_eps           = get_f("clip.vision.attention.layer_norm_epsilon", 1e-5f);
    cfg.rope_freq_base     = get_f("clip.rope.freq_base", 10000.0f);
    cfg.use_silu           = get_i("clip.use_silu", 1) != 0;

    if (const auto* m = gguf.get_meta("clip.vision.image_mean")) {
        if (m->arr_f64.size() == 3) {
            for (int c = 0; c < 3; ++c) cfg.image_mean[c] = (float)m->arr_f64[(size_t)c];
        }
    }
    if (const auto* s = gguf.get_meta("clip.vision.image_std")) {
        if (s->arr_f64.size() == 3) {
            for (int c = 0; c < 3; ++c) cfg.image_std[c] = (float)s->arr_f64[(size_t)c];
        }
    }
    if (cfg.hidden_size <= 0 || cfg.head_count <= 0 || cfg.hidden_size % cfg.head_count != 0) {
        err = "invalid mmproj hidden_size/head_count";
        return false;
    }
    if (!gguf.has("v.patch_embd.weight") || !gguf.has("mm.patch_merger.weight")) {
        err = "mmproj GGUF missing Pixtral vision/merger tensors";
        return false;
    }
    return true;
}

class NcMmprojEncoder {
public:
    ~NcMmprojEncoder() { unload(); }

    bool is_loaded() const { return loaded_; }
    const NcMmprojConfig& config() const { return cfg_; }

    bool load(const std::string& path, int cuda_dev, std::string& err) {
        return load(path, cuda_dev, false, err);
    }

    // cpu_only (--mmproj-cpu 1) or STRATA_MMPROJ_CPU=1 runs the whole encoder on the CPU and never
    // reserves CUDA scratch, so the GPUs keep their VRAM for the expert pools.
    bool load(const std::string& path, int cuda_dev, bool cpu_only, std::string& err) {
        unload();
        cuda_dev_ = cuda_dev;
        if (!gguf_.open(path, err)) return false;
        if (!parse_mmproj_config(gguf_, cfg_, err)) { gguf_.close(); return false; }

        // Preload small F32 vectors (norms, patch_embd, img_break); stream quantized block weights on demand
        if (!gguf_.read_tensor_f32("v.patch_embd.weight", patch_embd_, err)) return false;
        if (!gguf_.read_tensor_f32("v.pre_ln.weight", pre_ln_, err)) return false;
        if (!gguf_.read_tensor_f32("mm.input_norm.weight", mm_input_norm_, err)) return false;
        if (!gguf_.read_tensor_f32("mm.patch_merger.weight", mm_patch_merger_, err)) return false;
        if (gguf_.has("v.token_embd.img_break")) {
            if (!gguf_.read_tensor_f32("v.token_embd.img_break", img_break_, err)) return false;
        }
        ln1_.resize((size_t)cfg_.block_count);
        ln2_.resize((size_t)cfg_.block_count);
        for (int i = 0; i < cfg_.block_count; ++i) {
            std::string p = "v.blk." + std::to_string(i);
            if (!gguf_.read_tensor_f32(p + ".ln1.weight", ln1_[(size_t)i], err)) return false;
            if (!gguf_.read_tensor_f32(p + ".ln2.weight", ln2_[(size_t)i], err)) return false;
        }
        loaded_ = true;
        // STRATA_MMPROJ_CPU=1 keeps the vision encoder on the CPU: no CUDA scratch is reserved, so the
        // GPUs keep all their VRAM for the expert pools. Vision is rare, so the slower path is opt-in.
        cpu_mode_ = cpu_only || mmproj_cpu_env();
        if (cpu_mode_) {
            std::fprintf(stderr, "[mmproj] CPU vision path enabled (%s)\n",
                         cpu_only ? "--mmproj-cpu" : "STRATA_MMPROJ_CPU");
            return true;
        }
        // Reserve the persistent scratch up front for the largest image the config allows, so the
        // engine can size the MoE expert pools around it (see NcEngine::load) and request-time
        // encodes never allocate.
        cudaSetDevice(cuda_dev_);
        int cc_major = 8;
        cudaDeviceGetAttribute(&cc_major, cudaDevAttrComputeCapabilityMajor, cuda_dev_);
        const size_t elem_sz = (cc_major >= 8) ? 2u : 4u;
        if (!ensure_scratch(max_patches(cfg_), elem_sz, err)) {
            enable_cpu_fallback("CUDA scratch allocation failed: " + err);
            free_scratch(scratch_);
            err.clear();
        }
        return true;
    }

    void unload() {
        loaded_ = false;
        cpu_mode_ = false;
        cpu_fallback_warned_ = false;
        if (scratch_.total_bytes != 0) {
            cudaSetDevice(cuda_dev_);
            free_scratch(scratch_);
        }
        gguf_.close();
        patch_embd_.clear();
        pre_ln_.clear();
        mm_input_norm_.clear();
        mm_patch_merger_.clear();
        img_break_.clear();
        ln1_.clear();
        ln2_.clear();
    }

    bool encode_image_file(const std::string& path, std::vector<uint16_t>& out_bf16,
                           int& out_tokens, std::string& err) const {
        int w = 0, h = 0, ch = 0;
        uint8_t* rgb = stbi_load(path.c_str(), &w, &h, &ch, 3);
        if (!rgb) {
            err = "failed to decode image file: " + path;
            return false;
        }
        bool ok = encode_rgb(rgb, w, h, out_bf16, out_tokens, err);
        stbi_image_free(rgb);
        return ok;
    }

    bool encode_image_url(const std::string& url, std::vector<uint16_t>& out_bf16,
                          int& out_tokens, std::string& err) const {
        if (url.rfind("data:image/", 0) == 0) {
            size_t comma = url.find(',');
            if (comma == std::string::npos) { err = "invalid data URI image"; return false; }
            std::vector<uint8_t> raw = decode_base64(url.data() + comma + 1, url.size() - comma - 1);
            int w = 0, h = 0, ch = 0;
            uint8_t* rgb = stbi_load_from_memory(raw.data(), (int)raw.size(), &w, &h, &ch, 3);
            if (!rgb) { err = "failed to decode base64 image"; return false; }
            bool ok = encode_rgb(rgb, w, h, out_bf16, out_tokens, err);
            stbi_image_free(rgb);
            return ok;
        }
        err = "image_url over HTTP must use a data:image/...;base64,... URI";
        return false;
    }

    bool encode_rgb(const uint8_t* rgb, int src_w, int src_h,
                    std::vector<uint16_t>& out_bf16, int& out_tokens, std::string& err) const {
        if (!loaded_) { err = "mmproj encoder not loaded"; return false; }
        if (!rgb || src_w <= 0 || src_h <= 0) { err = "invalid RGB image"; return false; }

        const int unit = cfg_.patch_size * cfg_.spatial_merge_size;
        // Image preparation as the Pixtral preprocessor config describes it (bicubic): cap the longest edge at image_size,
        // round to nearest, align UP to patch*merge, cubic convolution kernel with a=-0.75 and half-pixel centres, no clipping.
        const double ratio = std::max(1.0, (double)std::max(src_w, src_h) / (double)cfg_.image_size);
        auto align_up = [&](int n) {
            int v = std::max(1, (int)std::nearbyint((double)n / ratio));
            return (v + unit - 1) / unit * unit;
        };
        const int dst_w = align_up(src_w), dst_h = align_up(src_h);
        struct Tap { int p[4]; float w[4]; };
        auto taps = [](int n, int m) {
            std::vector<Tap> t((size_t)m);
            constexpr float A = -0.75f;
            for (int i = 0; i < m; ++i) {
                const double z = (i + 0.5) * ((double)n / m) - 0.5;
                const int b0 = (int)std::floor(z);
                const float x = (float)(z - b0), y = 1.0f - x;
                for (int j = 0; j < 4; ++j) t[(size_t)i].p[j] = std::clamp(b0 + j - 1, 0, n - 1);
                float* w = t[(size_t)i].w;
                w[0] = A * x * y * y;
                w[1] = ((A + 2) * x - (A + 3)) * x * x + 1;
                w[2] = ((A + 2) * y - (A + 3)) * y * y + 1;
                w[3] = 1 - w[0] - w[1] - w[2];
            }
            return t;
        };
        const auto TX = taps(src_w, dst_w), TY = taps(src_h, dst_h);

        std::vector<float> img((size_t)3 * dst_h * dst_w);
        for (int y = 0; y < dst_h; ++y) {
            const Tap& ty = TY[(size_t)y];
            for (int x = 0; x < dst_w; ++x) {
                const Tap& tx = TX[(size_t)x];
                for (int c = 0; c < 3; ++c) {
                    float v = 0.0f;
                    for (int j = 0; j < 4; ++j)
                        for (int i = 0; i < 4; ++i)
                            v += (float)rgb[((size_t)ty.p[j] * src_w + tx.p[i]) * 3 + c] * (tx.w[i] * ty.w[j]);
                    img[(size_t)c * dst_h * dst_w + (size_t)y * dst_w + x] =
                        (v / 255.0f - cfg_.image_mean[c]) / cfg_.image_std[c];
                }
            }
        }

        const int ps = cfg_.patch_size;
        const int nh = dst_h / ps;
        const int nw = dst_w / ps;
        const int N = nh * nw;
        const int H = cfg_.hidden_size;
        const int F = cfg_.ffn_size;
        const int n_heads = cfg_.head_count;
        const int hd = H / n_heads;

        // Patch embedding conv2d: [N, H]
        std::vector<float> x((size_t)N * H, 0.0f);
        const int patch_elems = 3 * ps * ps;
        for (int py = 0; py < nh; ++py) {
            for (int px = 0; px < nw; ++px) {
                float* dst = x.data() + (size_t)(py * nw + px) * H;
                for (int oc = 0; oc < H; ++oc) {
                    const float* w_oc = patch_embd_.data() + (size_t)oc * patch_elems;
                    double acc = 0.0;
                    for (int c = 0; c < 3; ++c) {
                        for (int ky = 0; ky < ps; ++ky) {
                            const float* im_row = img.data() + ((size_t)c * dst_h + py * ps + ky) * dst_w + px * ps;
                            const float* wk_row = w_oc + ((size_t)c * ps + ky) * ps;
                            for (int kx = 0; kx < ps; ++kx) acc += (double)im_row[kx] * wk_row[kx];
                        }
                    }
                    dst[oc] = (float)acc;
                }
            }
        }
        rmsnorm_inplace(x.data(), pre_ln_.data(), N, H, cfg_.norm_eps);

        // Precompute 2D RoPE cos/sin [N, hd]
        std::vector<float> rope_cos((size_t)N * hd), rope_sin((size_t)N * hd);
        build_2d_rope(nh, nw, hd, cfg_.rope_freq_base, rope_cos.data(), rope_sin.data());

        // Set CUDA device and cuBLAS handle for fast linear projections (BF16-TC on sm_80+, FP32 on sm_75).
        // The temporary device buffers live in a persistent scratch owned by the encoder (allocated once,
        // reused for every image) so request-time encodes never need to carve VRAM out of the expert cache.
        // On the CPU path none of this is touched: the scratch is never reserved, grown or read.
        cublasHandle_t cublas = nullptr;
        bool use_bf16_tc = false;
        void* d_w = nullptr;
        void* d_a = nullptr;
        void* d_b = nullptr;
        float* d_qh = nullptr;
        float* d_kh = nullptr;
        float* d_vh = nullptr;
        float* d_oh = nullptr;
        float* d_scores = nullptr;
        if (!cpu_mode_) {
            cudaSetDevice(cuda_dev_);
            int cc_major = 8;
            cudaDeviceGetAttribute(&cc_major, cudaDevAttrComputeCapabilityMajor, cuda_dev_);
            use_bf16_tc = (cc_major >= 8);
            const size_t elem_sz = use_bf16_tc ? 2u : 4u;
            if (!ensure_scratch(N, elem_sz, err)) {
                enable_cpu_fallback("CUDA scratch allocation failed: " + err);
                free_scratch(scratch_);
                err.clear();
            } else if (cublasCreate(&cublas) != CUBLAS_STATUS_SUCCESS) {
                err = "mmproj cublasCreate failed";
                return false;
            }
            d_w = scratch_.d_w;
            d_a = scratch_.d_a;
            d_b = scratch_.d_b;
            d_qh = scratch_.d_qh;
            d_kh = scratch_.d_kh;
            d_vh = scratch_.d_vh;
            d_oh = scratch_.d_oh;
            d_scores = scratch_.d_scores;
        }

        auto gpu_linear = [&](const std::string& tname, const std::vector<float>& in, int rows, int in_d, int out_d,
                              std::vector<float>& out) -> bool {
            std::vector<float> wf;
            if (!gguf_.read_tensor_f32(tname, wf, err)) return false;
            if ((int)wf.size() != out_d * in_d) {
                err = "mmproj linear dim mismatch for " + tname;
                return false;
            }
            if (cpu_mode_) {
                out.resize((size_t)rows * out_d);
                cpu_gemm(rows, out_d, in_d, in.data(), wf.data(), out.data());
                return true;
            }
            float alpha = 1.0f, beta = 0.0f;
            if (use_bf16_tc) {
                std::vector<uint16_t> wb(wf.size()), ab((size_t)rows * in_d), bb((size_t)rows * out_d);
                for (size_t i = 0; i < wf.size(); ++i) wb[i] = nc_dq::f32_to_bf16_rn(wf[i]);
                for (size_t i = 0; i < ab.size(); ++i) ab[i] = nc_dq::f32_to_bf16_rn(in[i]);
                cudaMemcpy(d_w, wb.data(), wb.size() * 2, cudaMemcpyHostToDevice);
                cudaMemcpy(d_a, ab.data(), ab.size() * 2, cudaMemcpyHostToDevice);
                cublasStatus_t st = cublasGemmEx(cublas, CUBLAS_OP_T, CUBLAS_OP_N,
                                                 out_d, rows, in_d, &alpha,
                                                 d_w, CUDA_R_16BF, in_d,
                                                 d_a, CUDA_R_16BF, in_d, &beta,
                                                 d_b, CUDA_R_16BF, out_d,
                                                 CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT_TENSOR_OP);
                if (st != CUBLAS_STATUS_SUCCESS) { err = "mmproj cublasGemmEx failed"; return false; }
                cudaMemcpy(bb.data(), d_b, bb.size() * 2, cudaMemcpyDeviceToHost);
                out.resize(bb.size());
                for (size_t i = 0; i < bb.size(); ++i) {
                    uint32_t u = (uint32_t)bb[i] << 16;
                    std::memcpy(&out[i], &u, 4);
                }
            } else {
                cudaMemcpy(d_w, wf.data(), wf.size() * 4, cudaMemcpyHostToDevice);
                cudaMemcpy(d_a, in.data(), (size_t)rows * in_d * 4, cudaMemcpyHostToDevice);
                cublasStatus_t st = cublasGemmEx(cublas, CUBLAS_OP_T, CUBLAS_OP_N,
                                                 out_d, rows, in_d, &alpha,
                                                 d_w, CUDA_R_32F, in_d,
                                                 d_a, CUDA_R_32F, in_d, &beta,
                                                 d_b, CUDA_R_32F, out_d,
                                                 CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT);
                if (st != CUBLAS_STATUS_SUCCESS) { err = "mmproj cublasGemmEx(F32) failed"; return false; }
                out.resize((size_t)rows * out_d);
                cudaMemcpy(out.data(), d_b, out.size() * 4, cudaMemcpyDeviceToHost);
            }
            return true;
        };

        // Every host buffer here is sized from the actual patch count N of this image. The CPU path
        // never consults the GPU scratch capacity (max_patches / ensure_scratch), so any image size
        // encodes, bounded only by host RAM; the GPU path reserves or grows its scratch as before.
        std::vector<float> hnorm((size_t)N * H), q, k, v, attn_out((size_t)N * H), proj, gate, up, ff_in((size_t)N * F), ff_out;
        bool ok = true;
        for (int bi = 0; bi < cfg_.block_count && ok; ++bi) {
            const std::string bp = "v.blk." + std::to_string(bi);
            std::memcpy(hnorm.data(), x.data(), (size_t)N * H * sizeof(float));
            rmsnorm_inplace(hnorm.data(), ln1_[(size_t)bi].data(), N, H, cfg_.norm_eps);

            ok = gpu_linear(bp + ".attn_q.weight", hnorm, N, H, H, q) &&
                 gpu_linear(bp + ".attn_k.weight", hnorm, N, H, H, k) &&
                 gpu_linear(bp + ".attn_v.weight", hnorm, N, H, H, v);
            if (!ok) break;

            apply_2d_rope(q.data(), N, n_heads, hd, rope_cos.data(), rope_sin.data());
            apply_2d_rope(k.data(), N, n_heads, hd, rope_cos.data(), rope_sin.data());

            // Bidirectional multi-head attention (per-head cuBLAS GEMM + CUDA softmax on the GPU path,
            // f32 score / softmax / value GEMMs on the CPU path).
            const float inv_sqrt_d = 1.0f / std::sqrt((float)hd);
            if (cpu_mode_) {
                cpu_attention(q.data(), k.data(), v.data(), attn_out.data(), N, n_heads, hd, inv_sqrt_d);
            } else {
                std::vector<float> qh((size_t)N * H), kh((size_t)N * H), vh((size_t)N * H), oh((size_t)N * H);
                for (int h = 0; h < n_heads; ++h) {
                    for (int i = 0; i < N; ++i) {
                        std::memcpy(&qh[((size_t)h * N + i) * hd], &q[((size_t)i * n_heads + h) * hd], (size_t)hd * sizeof(float));
                        std::memcpy(&kh[((size_t)h * N + i) * hd], &k[((size_t)i * n_heads + h) * hd], (size_t)hd * sizeof(float));
                        std::memcpy(&vh[((size_t)h * N + i) * hd], &v[((size_t)i * n_heads + h) * hd], (size_t)hd * sizeof(float));
                    }
                }
                cudaMemcpy(d_qh, qh.data(), qh.size() * sizeof(float), cudaMemcpyHostToDevice);
                cudaMemcpy(d_kh, kh.data(), kh.size() * sizeof(float), cudaMemcpyHostToDevice);
                cudaMemcpy(d_vh, vh.data(), vh.size() * sizeof(float), cudaMemcpyHostToDevice);
                float alpha = 1.0f, beta = 0.0f;
                for (int h = 0; h < n_heads; ++h) {
                    const size_t hoff = (size_t)h * N * hd;
                    cublasGemmEx(cublas, CUBLAS_OP_T, CUBLAS_OP_N,
                                 N, N, hd, &alpha,
                                 d_kh + hoff, CUDA_R_32F, hd,
                                 d_qh + hoff, CUDA_R_32F, hd, &beta,
                                 d_scores, CUDA_R_32F, N,
                                 CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT);
#ifdef __CUDACC__
                    k_mmproj_softmax_rows<<<N, 256>>>(d_scores, N, inv_sqrt_d);
#else
                    std::vector<float> h_sc((size_t)N * N);
                    cudaMemcpy(h_sc.data(), d_scores, h_sc.size() * sizeof(float), cudaMemcpyDeviceToHost);
                    for (int r = 0; r < N; ++r) {
                        float* rowp = h_sc.data() + (size_t)r * N;
                        float mx = -1e30f;
                        for (int j = 0; j < N; ++j) { rowp[j] *= inv_sqrt_d; if (rowp[j] > mx) mx = rowp[j]; }
                        float se = 0.0f;
                        for (int j = 0; j < N; ++j) { rowp[j] = std::exp(rowp[j] - mx); se += rowp[j]; }
                        const float isum = 1.0f / std::max(se, 1e-12f);
                        for (int j = 0; j < N; ++j) rowp[j] *= isum;
                    }
                    cudaMemcpy(d_scores, h_sc.data(), h_sc.size() * sizeof(float), cudaMemcpyHostToDevice);
#endif
                    cublasGemmEx(cublas, CUBLAS_OP_N, CUBLAS_OP_N,
                                 hd, N, N, &alpha,
                                 d_vh + hoff, CUDA_R_32F, hd,
                                 d_scores, CUDA_R_32F, N, &beta,
                                 d_oh + hoff, CUDA_R_32F, hd,
                                 CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT);
                }
                cudaMemcpy(oh.data(), d_oh, oh.size() * sizeof(float), cudaMemcpyDeviceToHost);
                for (int h = 0; h < n_heads; ++h) {
                    for (int i = 0; i < N; ++i) {
                        std::memcpy(&attn_out[((size_t)i * n_heads + h) * hd], &oh[((size_t)h * N + i) * hd], (size_t)hd * sizeof(float));
                    }
                }
            }

            if (!gpu_linear(bp + ".attn_out.weight", attn_out, N, H, H, proj)) { ok = false; break; }
            for (size_t i = 0; i < x.size(); ++i) x[i] += proj[i];

            std::memcpy(hnorm.data(), x.data(), (size_t)N * H * sizeof(float));
            rmsnorm_inplace(hnorm.data(), ln2_[(size_t)bi].data(), N, H, cfg_.norm_eps);

            ok = gpu_linear(bp + ".ffn_gate.weight", hnorm, N, H, F, gate) &&
                 gpu_linear(bp + ".ffn_up.weight", hnorm, N, H, F, up);
            if (!ok) break;
            for (size_t i = 0; i < ff_in.size(); ++i) {
                float g = gate[i];
                ff_in[i] = (g / (1.0f + std::exp(-g))) * up[i];
            }
            if (!gpu_linear(bp + ".ffn_down.weight", ff_in, N, F, H, ff_out)) { ok = false; break; }
            for (size_t i = 0; i < x.size(); ++i) x[i] += ff_out[i];
        }

        if (ok) {
            rmsnorm_inplace(x.data(), mm_input_norm_.data(), N, H, cfg_.norm_eps);
            const int sm = cfg_.spatial_merge_size;
            const int mh = nh / sm;
            const int mw = nw / sm;
            const int M = mh * mw;
            const int merge_in_dim = sm * sm * H;
            std::vector<float> merged((size_t)M * H, 0.0f);
            for (int my = 0; my < mh; ++my) {
                for (int mx = 0; mx < mw; ++mx) {
                    float* dst = merged.data() + (size_t)(my * mw + mx) * H;
                    std::vector<float> cat((size_t)merge_in_dim);
                    for (int c = 0; c < H; ++c) {
                        for (int dy = 0; dy < sm; ++dy) {
                            for (int dx = 0; dx < sm; ++dx) {
                                const float* src = x.data() + (size_t)((my * sm + dy) * nw + (mx * sm + dx)) * H;
                                cat[(size_t)(c * sm * sm + dy * sm + dx)] = src[c];
                            }
                        }
                    }
                    for (int o = 0; o < H; ++o) {
                        const float* wrow = mm_patch_merger_.data() + (size_t)o * merge_in_dim;
                        double acc = 0.0;
                        for (int k_i = 0; k_i < merge_in_dim; ++k_i) acc += (double)cat[(size_t)k_i] * wrow[k_i];
                        dst[o] = (float)acc;
                    }
                }
            }

            std::vector<float> p1, p2;
            ok = gpu_linear("mm.1.weight", merged, M, H, cfg_.projection_dim, p1);
            if (ok) {
                for (float& v_i : p1) {
                    v_i = 0.5f * v_i * (1.0f + std::erff(v_i * 0.7071067811865475f));
                }
                ok = gpu_linear("mm.2.weight", p1, M, cfg_.projection_dim, cfg_.projection_dim, p2);
            }
            if (ok) {
                const bool has_brk = !img_break_.empty() && (int)img_break_.size() == cfg_.projection_dim;
                out_tokens = has_brk ? (mh * mw + std::max(0, mh - 1)) : M;
                out_bf16.resize((size_t)out_tokens * cfg_.projection_dim);
                size_t wpos = 0;
                for (int my = 0; my < mh; ++my) {
                    for (int mx = 0; mx < mw; ++mx) {
                        const float* src = p2.data() + (size_t)(my * mw + mx) * cfg_.projection_dim;
                        for (int d = 0; d < cfg_.projection_dim; ++d) {
                            out_bf16[wpos++] = nc_dq::f32_to_bf16_rn(src[d]);
                        }
                    }
                    if (has_brk && my + 1 < mh) {
                        for (int d = 0; d < cfg_.projection_dim; ++d) {
                            out_bf16[wpos++] = nc_dq::f32_to_bf16_rn(img_break_[(size_t)d]);
                        }
                    }
                }
                double sum2 = 0.0; int nans = 0;
                for (float v_i : p2) {
                    if (!std::isfinite(v_i)) nans++;
                    else sum2 += (double)v_i * v_i;
                }
                std::fprintf(stderr, "[mmproj] %dx%d -> %dx%d patches -> %d vision tokens (rms=%.4f, nans=%d)\n",
                             dst_w, dst_h, nw, nh, out_tokens, std::sqrt(sum2 / std::max<size_t>(1, p2.size())), nans);
            }
        }

        if (cublas) cublasDestroy(cublas);
        return ok;
    }

private:
    struct Scratch {
        void* d_w = nullptr;
        void* d_a = nullptr;
        void* d_b = nullptr;
        float* d_qh = nullptr;
        float* d_kh = nullptr;
        float* d_vh = nullptr;
        float* d_oh = nullptr;
        float* d_scores = nullptr;
        int n_patches = 0;
        size_t elem_sz = 0;
        size_t total_bytes = 0;
    };

    // Largest patch count the preprocessor can produce: both dst edges are capped at image_size and
    // aligned up to patch_size*spatial_merge_size, so N <= (align_up(image_size)/patch_size)^2.
    static int max_patches(const NcMmprojConfig& cfg) {
        const int ps = std::max(1, cfg.patch_size);
        const int unit = ps * std::max(1, cfg.spatial_merge_size);
        const int edge = (std::max(1, cfg.image_size) + unit - 1) / unit * unit;
        const int side = edge / ps;
        return std::max(1, side * side);
    }

    static void scratch_sizes(const NcMmprojConfig& cfg, int n_patches, size_t elem_sz,
                              size_t& w_bytes, size_t& ab_bytes, size_t& head_bytes, size_t& score_bytes) {
        const int H = cfg.hidden_size, F = cfg.ffn_size, P = cfg.projection_dim;
        const size_t w_elems = (size_t)std::max(H, F) * std::max(H, std::max(F, P));
        const size_t act_elems = (size_t)n_patches * std::max(H, F);
        w_bytes = w_elems * elem_sz;
        ab_bytes = act_elems * elem_sz;
        head_bytes = (size_t)n_patches * (size_t)H * sizeof(float);
        score_bytes = (size_t)n_patches * (size_t)n_patches * sizeof(float);
    }

    static void free_scratch(Scratch& s) {
        if (s.d_w) cudaFree(s.d_w);
        if (s.d_a) cudaFree(s.d_a);
        if (s.d_b) cudaFree(s.d_b);
        if (s.d_qh) cudaFree(s.d_qh);
        if (s.d_kh) cudaFree(s.d_kh);
        if (s.d_vh) cudaFree(s.d_vh);
        if (s.d_oh) cudaFree(s.d_oh);
        if (s.d_scores) cudaFree(s.d_scores);
        s = Scratch{};
    }

    // Reuse the persistent scratch when it is large enough; otherwise grow it once if VRAM allows.
    // GPU path only: the CPU path sizes its host buffers from the actual patch count and never calls this.
    bool ensure_scratch(int n_patches, size_t elem_sz, std::string& err) const {
        if (n_patches > 0 && scratch_.n_patches >= n_patches && scratch_.elem_sz == elem_sz && scratch_.d_w) {
            return true;
        }
        if (n_patches <= 0) { err = "mmproj invalid patch count"; return false; }

        size_t w_b = 0, ab_b = 0, head_b = 0, score_b = 0;
        scratch_sizes(cfg_, n_patches, elem_sz, w_b, ab_b, head_b, score_b);
        const size_t need = w_b + 2 * ab_b + 4 * head_b + score_b;

        size_t free_b = 0, tot_b = 0;
        cudaMemGetInfo(&free_b, &tot_b);
        const size_t old_b = scratch_.total_bytes;
        if (free_b + old_b < need) {
            char msg[256];
            std::snprintf(msg, sizeof(msg),
                          "mmproj scratch needs %.1f MiB for %d patches but only %.1f MiB of VRAM is available",
                          (double)need / (1024.0 * 1024.0), n_patches,
                          (double)(free_b + old_b) / (1024.0 * 1024.0));
            err = msg;
            return false;
        }
        // When the free block alone cannot hold the new scratch, release the old one first.
        if (free_b < need) free_scratch(scratch_);

        Scratch next;
        next.n_patches = n_patches;
        next.elem_sz = elem_sz;
        next.total_bytes = need;
        const bool ok = cudaMalloc(&next.d_w, w_b) == cudaSuccess &&
                        cudaMalloc(&next.d_a, ab_b) == cudaSuccess &&
                        cudaMalloc(&next.d_b, ab_b) == cudaSuccess &&
                        cudaMalloc((void**)&next.d_qh, head_b) == cudaSuccess &&
                        cudaMalloc((void**)&next.d_kh, head_b) == cudaSuccess &&
                        cudaMalloc((void**)&next.d_vh, head_b) == cudaSuccess &&
                        cudaMalloc((void**)&next.d_oh, head_b) == cudaSuccess &&
                        cudaMalloc((void**)&next.d_scores, score_b) == cudaSuccess;
        if (!ok) {
            free_scratch(next);
            err = "mmproj scratch CUDA alloc failed";
            return false;
        }
        free_scratch(scratch_);
        scratch_ = next;
        return true;
    }

    static bool mmproj_cpu_env() {
        const char* e = std::getenv("STRATA_MMPROJ_CPU");
        return e != nullptr && std::atoi(e) != 0;
    }

    // One clear warning line, then the rest of the encode runs on the CPU.
    void enable_cpu_fallback(const std::string& why) const {
        if (!cpu_fallback_warned_) {
            std::fprintf(stderr, "[mmproj] %s; falling back to the CPU vision path (no CUDA scratch)\n",
                         why.c_str());
            cpu_fallback_warned_ = true;
        }
        cpu_mode_ = true;
    }

    // Split [0, n) across the hardware threads and run fn(begin, end) on each chunk.
    template <typename Fn>
    static void parallel_for(int n, Fn&& fn) {
        if (n <= 0) return;
        int hw = (int)std::thread::hardware_concurrency();
        if (hw <= 0) hw = 1;
        const int nth = std::max(1, std::min(hw, n));
        if (nth == 1) { fn(0, n); return; }
        const int chunk = (n + nth - 1) / nth;
        std::vector<std::thread> workers;
        workers.reserve((size_t)nth - 1);
        for (int t = 1; t < nth; ++t) {
            const int b = t * chunk;
            const int e = std::min(n, b + chunk);
            if (b >= e) break;
            workers.emplace_back([&fn, b, e] { fn(b, e); });
        }
        fn(0, std::min(n, chunk));
        for (std::thread& t : workers) t.join();
    }

    // Small f32 row-major GEMM: out[rows, out_d] = in[rows, in_d] * w[out_d, in_d]^T.
    static void cpu_gemm(int rows, int out_d, int in_d, const float* in, const float* w, float* out) {
        parallel_for(rows, [&](int r0, int r1) {
            for (int r = r0; r < r1; ++r) {
                const float* a = in + (size_t)r * in_d;
                float* c = out + (size_t)r * out_d;
                for (int o = 0; o < out_d; ++o) {
                    const float* wrow = w + (size_t)o * in_d;
                    float acc = 0.0f;
                    for (int k = 0; k < in_d; ++k) acc += a[k] * wrow[k];
                    c[o] = acc;
                }
            }
        });
    }

    // Bidirectional multi-head attention on the CPU: Q.K scores, softmax over the keys, V-weighted sum.
    // q/k/v/out are [tokens, heads, hd].
    static void cpu_attention(const float* q, const float* k, const float* v, float* out,
                              int N, int n_heads, int hd, float scale) {
        parallel_for(N, [&](int j0, int j1) {
            std::vector<float> p((size_t)N);
            for (int j = j0; j < j1; ++j) {
                for (int h = 0; h < n_heads; ++h) {
                    const float* qv = q + ((size_t)j * n_heads + h) * hd;
                    float mx = -1e30f;
                    for (int i = 0; i < N; ++i) {
                        const float* kv = k + ((size_t)i * n_heads + h) * hd;
                        float s = 0.0f;
                        for (int d = 0; d < hd; ++d) s += qv[d] * kv[d];
                        s *= scale;
                        p[(size_t)i] = s;
                        if (s > mx) mx = s;
                    }
                    float se = 0.0f;
                    for (int i = 0; i < N; ++i) {
                        const float e = std::exp(p[(size_t)i] - mx);
                        p[(size_t)i] = e;
                        se += e;
                    }
                    const float isum = 1.0f / std::max(se, 1e-12f);
                    float* ov = out + ((size_t)j * n_heads + h) * hd;
                    for (int d = 0; d < hd; ++d) ov[d] = 0.0f;
                    for (int i = 0; i < N; ++i) {
                        const float pv = p[(size_t)i] * isum;
                        const float* vv = v + ((size_t)i * n_heads + h) * hd;
                        for (int d = 0; d < hd; ++d) ov[d] += pv * vv[d];
                    }
                }
            }
        });
    }

    static void rmsnorm_inplace(float* x, const float* w, int rows, int dim, float eps) {
        for (int r = 0; r < rows; ++r) {
            float* row = x + (size_t)r * dim;
            double ss = 0.0;
            for (int c = 0; c < dim; ++c) ss += (double)row[c] * row[c];
            float inv = 1.0f / std::sqrt((float)(ss / dim) + eps);
            for (int c = 0; c < dim; ++c) row[c] = row[c] * inv * w[c];
        }
    }

    static void build_2d_rope(int nh, int nw, int hd, float base, float* out_cos, float* out_sin) {
        // Pixtral 2D RoPE as in the model card: row and column positions rotate alternate frequency slots (interleaved).
        // Normal (non-NeoX) adjacent pairs (2*i, 2*i+1) in each half:
        //   first half  [0, hd/2):    pos_h (py), inv_freq_even = base^(-4*i / hd)
        //   second half [hd/2, hd):   pos_w (px), inv_freq_odd  = base^(-(4*i + 2) / hd)
        const int half = hd / 2;
        const int qtr = half / 2;
        std::vector<float> inv_h((size_t)qtr), inv_w((size_t)qtr);
        for (int i = 0; i < qtr; ++i) {
            inv_h[(size_t)i] = 1.0f / std::pow(base, (4.0f * i) / (float)hd);
            inv_w[(size_t)i] = 1.0f / std::pow(base, (4.0f * i + 2.0f) / (float)hd);
        }
        for (int py = 0; py < nh; ++py) {
            for (int px = 0; px < nw; ++px) {
                float* c = out_cos + (size_t)(py * nw + px) * hd;
                float* s = out_sin + (size_t)(py * nw + px) * hd;
                for (int i = 0; i < qtr; ++i) {
                    const float th = py * inv_h[(size_t)i];
                    const float tw = px * inv_w[(size_t)i];
                    const float ch = std::cos(th), sh = std::sin(th);
                    const float cw = std::cos(tw), sw = std::sin(tw);
                    c[2 * i]            = ch; c[2 * i + 1]        = ch;
                    s[2 * i]            = sh; s[2 * i + 1]        = sh;
                    c[half + 2 * i]     = cw; c[half + 2 * i + 1] = cw;
                    s[half + 2 * i]     = sw; s[half + 2 * i + 1] = sw;
                }
            }
        }
    }

    static void apply_2d_rope(float* t, int N, int n_heads, int hd, const float* rcos, const float* rsin) {
        const int half = hd / 2;
        for (int tok = 0; tok < N; ++tok) {
            const float* c = rcos + (size_t)tok * hd;
            const float* s = rsin + (size_t)tok * hd;
            for (int h = 0; h < n_heads; ++h) {
                float* v = t + ((size_t)tok * n_heads + h) * hd;
                for (int i = 0; i < half; ++i) {
                    const float x0 = v[2 * i];
                    const float x1 = v[2 * i + 1];
                    v[2 * i]     = x0 * c[2 * i] - x1 * s[2 * i];
                    v[2 * i + 1] = x0 * s[2 * i] + x1 * c[2 * i];
                }
            }
        }
    }

    static std::vector<uint8_t> decode_base64(const char* s, size_t len) {
        static const std::array<int8_t, 256> T = [] {
            std::array<int8_t, 256> t{};
            t.fill(-1);
            const char* alphabet = "ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789+/";
            for (int i = 0; i < 64; ++i) t[(uint8_t)alphabet[i]] = (int8_t)i;
            return t;
        }();
        std::vector<uint8_t> out;
        out.reserve((len * 3) / 4);
        uint32_t val = 0;
        int valb = -8;
        for (size_t i = 0; i < len; ++i) {
            int8_t d = T[(uint8_t)s[i]];
            if (d == -1) continue;
            val = (val << 6) + (uint32_t)d;
            valb += 6;
            if (valb >= 0) {
                out.push_back((uint8_t)((val >> valb) & 0xFF));
                valb -= 8;
            }
        }
        return out;
    }

    bool loaded_ = false;
    int cuda_dev_ = 0;
    NcMmprojConfig cfg_;
    NcGgufDir gguf_;
    std::vector<float> patch_embd_, pre_ln_, mm_input_norm_, mm_patch_merger_, img_break_;
    std::vector<std::vector<float>> ln1_, ln2_;
    mutable Scratch scratch_;  // persistent cuBLAS temporaries, reused across encodes
    mutable bool cpu_mode_ = false;  // vision runs on the CPU; no CUDA scratch is reserved
    mutable bool cpu_fallback_warned_ = false;  // the automatic CPU fallback warning is printed once
};

} // namespace strata::nemochonk
