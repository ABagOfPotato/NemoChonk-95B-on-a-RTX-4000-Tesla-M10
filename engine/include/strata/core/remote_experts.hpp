#pragma once
#include <atomic>
#include <functional>
#include <thread>

#include "strata/core/expert_cache.hpp"
#include "strata/core/expert_source.hpp"

#include <cuda_runtime.h>

#include <atomic>
#include <cstdint>
#include <mutex>
#include <string>
#include <utility>
#include <vector>

namespace strata::core {
class RemoteExpertOpt;

/// A static, profile-filled expert tier on another CUDA device. CUDA0 keeps all
/// dense weights and state; results return through the existing pinned CPU rows.
class RemoteExperts {
public:
    RemoteExperts() = default;
    ~RemoteExperts();
    RemoteExperts(const RemoteExperts&) = delete;
    RemoteExperts& operator=(const RemoteExperts&) = delete;

    /// Initialise the device before the host expert arena registers
    /// tens of GiB of portable mapped memory with CUDA.
    static bool preflight(int device, double& free_gib, std::string& err);
    bool open(int device, int slots, int64_t layers, int64_t experts,
              const std::vector<std::pair<int32_t, int32_t>>& ranked,
              const ExpertCache& primary, ExpertSource& source,
              std::vector<uint8_t>& claimed, std::string& err, bool auto_size = false);
    void close();

    /// `kind` is the primary verifier's classification (-1 = CPU candidate),
    /// or null on the one-token path. Entries already served on CUDA0 are excluded.
    bool begin(int64_t layer, const float* x, const int32_t* ids, int64_t n_tok,
               int64_t k, const int32_t* kind, const int32_t* primary_res,
               std::string& err);
    bool owns(int64_t index) const { return owned_[(size_t) index] != 0; }
    /// This helper's cache holds (layer, expert): begin() will take its rows unless the plan gave them away.
    // HomeAI patch 0021: with STRATA_REMOTE_IPC the cache lives in the helper process; the proxy keeps the list of what it holds
    bool holds(int64_t layer, int32_t expert) const {
        return ipc_ ? ipc_held_[(size_t) layer * (size_t) n_expert_ + (size_t) expert] != 0 : cache_.slot_of(layer, expert) >= 0;
    }
    static int ipc_server_main();   ///< STRATA_REMOTE_SERVER=<tag>: serve this process's GPUs to a main process (never returns)
    bool optimized_decode() const { return remote_opt_ != nullptr; }
    bool finish(float* out, std::string& err);
    int64_t resident() const { return ipc_ ? ipc_resident_ : cache_.resident(); }
    int64_t computed() const { return computed_; }
    int64_t launched_layers() const { return launched_layers_; }
    double gib() const { return ipc_ ? ipc_gib_ : cache_.gib(); }
    uint64_t returned_bytes() const { return returned_bytes_; }
    uint64_t full_row_bytes() const { return full_row_bytes_; }
    /// host time spent in begin() (staging + launches) and in finish() (waiting for this GPU), cumulative
    double ms_begin() const { return ms_begin_; }
    double ms_wait() const { return ms_wait_; }

    /// STRATA_PREFILL_HELPER_SOURCE (opt-in): copy up to `n` cached blobs into the host buffers `dst[i]`
    /// on this helper's own stream and wait.  `hit[i]` is set where this helper held (layer, expert); the
    /// bytes are the ones open() filled from the same source, so the prompt path gets identical bytes.
    /// Misses are left to the caller.  False with `err` on a CUDA failure; the hits copied so far are
    /// complete (the stream is drained), so the caller falls back for the rest.  Safe from several threads
    /// (one stream, one lock): the prompt path's stager is threaded.
    bool copy_cached_blobs(const int32_t* layers, const int32_t* experts, uint8_t* const* dst, size_t n,
                           uint8_t* hit, std::string& err);

    /// HomeAI patch 0012: queue one batch of prompt-reading groups on this helper (its slice of each expert): x_host is [n_tok][n_embd] floats
    /// (pinned; uploaded and quantized when upload_x), group g = experts[g] with entries [start[g], start[g + 1]) reading x rows tok[i]; the partial
    /// rows land in out_host ([n_entries][n_embd], pinned).  pf_wait() waits for it.
    bool pf_batch(int64_t layer, const float* x_host, int n_tok, bool upload_x, const int32_t* experts, const int32_t* start, int n_groups,
                  const int32_t* tok, int n_entries, float* out_host, std::string& err);
    bool pf_wait(std::string& err);
    static constexpr int kPfTok = 4096, kPfEnt = 4096, kPfGroups = 256;

    /// HomeAI patch 0015: queue this helper's part of `n` blobs (planar or sliced slots) into dst (GGUF bytes); un_finish() waits and places the
    /// down pieces.  n <= kUn.  Every helper of a sliced set must be asked for the same blobs.
    bool un_queue(const int32_t* layers, const int32_t* experts, uint8_t* const* dst, int n, std::string& err);
    bool un_finish(const int32_t* layers, uint8_t* const* dst, int n, std::string& err);
    bool planar() const;
    static constexpr int kUn = 48;

private:
    friend class RemoteExpertOpt;
    void* ipc_ = nullptr;               ///< patch 0021: this helper's shared-memory channel (main process only)
    std::vector<uint8_t> ipc_held_;     ///< layers x experts: held by the helper process
    int64_t ipc_resident_ = 0;
    double ipc_gib_ = 0;
    bool ipc_pending_ = false;
    static bool ipc_preflight(int device, double& free_gib, std::string& err);
    bool ipc_open(int device, int slots, int64_t layers, int64_t experts, const std::vector<std::pair<int32_t, int32_t>>& ranked,
                  const ExpertCache& primary, ExpertSource& source, std::vector<uint8_t>& claimed, std::string& err, bool auto_size);
    void ipc_close();
    bool ipc_begin(int64_t layer, const float* x, const int32_t* ids, int64_t n_tok, int64_t k, const int32_t* kind,
                   const int32_t* primary_res, std::string& err);
    bool ipc_finish(float* out, std::string& err);
    static void ipc_serve(int idx, void* base);
    RemoteExpertOpt* remote_opt_ = nullptr;
    int device_ = -1;
    int64_t n_expert_ = 0;
    int32_t groups_ = 0;
    int64_t computed_ = 0;
    int64_t launched_layers_ = 0;
    uint64_t returned_bytes_ = 0;
    uint64_t full_row_bytes_ = 0;
    double ms_begin_ = 0, ms_wait_ = 0;
    ExpertCache cache_;
    cudaStream_t stream_ = nullptr;
    cudaStream_t read_stream_ = nullptr;   ///< STRATA_PREFILL_HELPER_SOURCE: cache -> host copies
    std::mutex read_mu_;                   ///< one cache reader at a time (the stager is threaded)
    float* h_x_ = nullptr;
    float* h_out_ = nullptr;
    void* h_meta_ = nullptr;
    float* d_x_ = nullptr;
    float* z_x_ = nullptr;     ///< h_x_ as the helper GPU sees it (zero-copy: no input copy per layer)
    float* z_out_ = nullptr;   ///< h_out_ as the helper GPU sees it (zero-copy: no result copy)
    bool zero_copy_ = false;
    // HomeAI patch 0012 (prompt reading on the helpers): device and pinned buffers, allocated on first use
    float* d_pf_x_ = nullptr;
    uint8_t* d_pf_q8_ = nullptr;
    uint8_t* d_pf_hq_ = nullptr;
    float* d_pf_out_ = nullptr;
    void* d_pf_meta_ = nullptr;
    void* h_pf_meta_ = nullptr;
    // HomeAI patch 0014 (STRATA_REMOTE_PAR=1): the CUDA part of begin() runs on this helper's own thread, so the helpers are staged side by side
    std::thread par_thread_;
    std::atomic<int> par_state_{0};      ///< 0 idle, 1 a job is posted, 2 the job is done
    std::atomic<bool> par_quit_{false};
    std::function<bool()> par_job_;
    std::string par_err_;
    bool par_ok_ = true;
    void par_post(std::function<bool()> job);
    // HomeAI patch 0015: the planar / sliced slots as a prompt-reading weight source (un-layout on the die, pieces copied back)
    uint8_t* d_un_ = nullptr;
    void* d_un_ptr_ = nullptr;
    void* h_un_ptr_ = nullptr;
    uint8_t* h_un_down_ = nullptr;
    int un_n_ = 0;
    cudaStream_t warm_stream_ = nullptr;   ///< HomeAI patch 0016 (STRATA_REMOTE_KEEPWARM)
    unsigned* d_warm_sink_ = nullptr;
    int q8s_slice_ = -1;       ///< HomeAI patch 0010 (STRATA_REMOTE_Q8S): which slice of every expert this helper holds; -1 = whole experts
    float* d_out_ = nullptr;
    uint8_t* d_q8_ = nullptr;
    float* d_scales_ = nullptr;
    float* d_xr_ = nullptr;                 // APR: the Hadamard-rotated expert input (CAP x H)
    const float* d_sx_ = nullptr;           // APR: device sign vectors (x: H, h: FF); nullptr = identity
    const float* d_sh_ = nullptr;
    void* d_scratch_ = nullptr;
    void* d_meta_ = nullptr;  ///< one contiguous upload of grouped indices, instead of five small copies
    int32_t* d_start_ = nullptr;
    int32_t* d_dst_ = nullptr;
    int32_t* d_tok_ = nullptr;
    int32_t* d_count_ = nullptr;
    unsigned long long* d_ptr_ = nullptr;
    std::vector<uint8_t> owned_;
    std::vector<uint8_t> layers_present_;
    std::vector<int32_t> group_of_, group_id_;
    std::vector<int32_t> start_, dst_, tok_, original_row_;
    std::vector<unsigned long long> ptr_;
};

/// STRATA_PREFILL_HELPER_SOURCE (opt-in): the prompt path's view of the expert tiers, where a blob a helper
/// GPU already holds in its VRAM cache is copied from that cache instead of being read from the files again.
/// Everything else is forwarded to `fallback` unchanged, so its batched unbuffered reads, its pinned RAM copy
/// and the prompt path's own decisions keep their meaning.  Nothing is cached here: every call asks the
/// helpers, so an entry an adaptive tier moves between requests is a miss (a file read), never a wrong blob.
///
/// The serve loop builds this only for a serial request path (no batch slots, no layer split), while the
/// helpers are idle: during a prompt read the helper GPUs compute nothing, so their caches can be read
/// without ordering the copies against their kernel streams.
class RemotePrefillSource final : public ExpertSource {
public:
    RemotePrefillSource(ExpertSource& fallback, const std::vector<RemoteExperts*>& helpers)
        : fallback_(fallback), helpers_(helpers) {}

    /// Whether any helper's VRAM cache holds (layer, expert) right now.
    bool from_helper(int64_t layer, int64_t expert) const {
        for (const RemoteExperts* h : helpers_) if (h->holds(layer, (int32_t) expert)) return true;
        return false;
    }
    /// Blobs / bytes this source has taken from the helpers so far (the per-request evidence line).
    uint64_t helper_blobs() const { return helper_blobs_.load(std::memory_order_relaxed); }
    uint64_t helper_bytes() const { return helper_bytes_.load(std::memory_order_relaxed); }

    const uint8_t* blob(int64_t layer, int64_t expert) override { return fallback_.blob(layer, expert); }
    const uint8_t* blob_stable(int64_t layer, int64_t expert) override {
        return fallback_.blob_stable(layer, expert);
    }
    int blob_parts(int64_t layer, int64_t expert, BlobPart* out) override {
        return from_helper(layer, expert) ? 0 : fallback_.blob_parts(layer, expert, out);
    }
    int64_t reads() const override { return fallback_.reads(); }
    bool pinned(int64_t layer, int64_t expert) const override {
        return from_helper(layer, expert) ? false : fallback_.pinned(layer, expert);
    }
    void begin_layer(int64_t layer, const int32_t* ids, int64_t k) override {
        fallback_.begin_layer(layer, ids, k);
    }
    const uint8_t* device_alias(int64_t layer, int64_t expert) const override {
        return from_helper(layer, expert) ? nullptr : fallback_.device_alias(layer, expert);
    }
    void prefetch(int64_t layer, int64_t expert) override { fallback_.prefetch(layer, expert); }
    uint64_t release(int64_t layer, int64_t expert) override {
        return from_helper(layer, expert) ? 0 : fallback_.release(layer, expert);
    }
    bool pcie_layer(int64_t layer) const override { return fallback_.pcie_layer(layer); }
    /// True where a helper holds the blob: the prompt path's stager must then take the copy_blob(s) route,
    /// which is where the cache-to-host copy happens.  Everywhere else the fallback answers as it always did.
    bool transient(int64_t layer, int64_t expert) const override {
        return from_helper(layer, expert) ? true : fallback_.transient(layer, expert);
    }
    double cached_share(int64_t samples) const override { return fallback_.cached_share(samples); }
    bool copy_blob(int64_t layer, int64_t expert, uint8_t* dst) override;
    bool copy_blobs(const int32_t* layers, const int32_t* experts, uint8_t* const* dst, size_t n) override;
    void prefetch(int64_t layer, const int64_t* experts, int64_t n) override {
        fallback_.prefetch(layer, experts, n);
    }
    void warm(int64_t layer, const int64_t* experts, int64_t n) override {
        fallback_.warm(layer, experts, n);
    }
    bool warms() const override { return fallback_.warms(); }
    bool advise_pairs(const std::pair<int32_t, int32_t>* pairs, int64_t n) const override {
        return fallback_.advise_pairs(pairs, n);
    }

private:
    void warn(const std::string& err);
    ExpertSource& fallback_;
    std::vector<RemoteExperts*> helpers_;
    std::atomic<uint64_t> helper_blobs_{0}, helper_bytes_{0};
    std::atomic<bool> warned_{false};
};
} // namespace strata::core
