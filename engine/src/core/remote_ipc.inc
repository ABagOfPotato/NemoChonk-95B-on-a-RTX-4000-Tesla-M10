// ---- HomeAI patch 0021: helper GPUs that live in ANOTHER PROCESS -------------------------------------------------------------------------
// Why: an RTX 5070 only works with NVIDIA's open kernel modules and a Tesla M10 only with the proprietary ones. Both module sets can be
// loaded side by side (experiments/strata-q8/coexist), but one process can talk to only one of them. So the engine is split:
//   main process   (sees the 5070 only)   STRATA_REMOTE_IPC=<tag>     RemoteExperts becomes a proxy: every call goes over shared memory
//   helper process (sees the M10s only)   STRATA_REMOTE_SERVER=<tag>  the same binary source built for sm_50; runs the real RemoteExperts
// One shared-memory segment per helper GPU (/dev/shm/strata-ripc-<tag>-<n>), one server thread per segment, both sides spin (the layer
// waits for the helper on the decode path, as in the one-process build). The helper has no model: the expert layout is sent once, and the
// weights of each expert it admits are fetched from the main process through the segment while its caches fill (start-up only).
// Not available through the proxy: the prompt-path helper features (pf_batch, un_queue, copy_cached_blobs) and --remote-expert-opt.
// This file is included at the end of remote_experts.cpp (it uses that file's CAP / H / check).
#include <fcntl.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <unistd.h>
#include <cerrno>

namespace strata::core {
namespace ripc {
enum : uint32_t { OP_INIT = 1, OP_PREFLIGHT, OP_OPEN, OP_BEGIN, OP_FINISH, OP_CLOSE };
enum : uint32_t { ST_IDLE = 0, ST_REQ = 1, ST_REPLY = 2, ST_NEED_BLOB = 3, ST_BLOB = 4 };
constexpr size_t kInts = 1ull << 20;     // integer area: 1 MiB .. 8 MiB
constexpr size_t kFlt = 8ull << 20;      // float area:   8 MiB .. 16 MiB
constexpr size_t kBlob = 16ull << 20;    // one expert:  16 MiB .. 64 MiB
constexpr size_t kSize = 64ull << 20;

struct Hdr {
    std::atomic<uint32_t> state;
    uint32_t op;
    int32_t ok;
    uint32_t pad;
    int64_t a[16];
    double d[4];
    char err[512];
};
struct Chan {
    uint8_t* base = nullptr;
    Hdr* h() const { return (Hdr*) base; }
    int32_t* ints() const { return (int32_t*) (base + kInts); }
    float* flt() const { return (float*) (base + kFlt); }
    uint8_t* blob() const { return base + kBlob; }
};
struct LayWire { int64_t native, n_layers, n_expert, version; uint64_t max_blob, total, n_fmt, n_off, n_bytes; };

const char* client_tag() {
    static const char* t = std::getenv("STRATA_REMOTE_IPC");
    return (t && t[0]) ? t : nullptr;
}

static bool map_segment(Chan& c, const char* tag, int idx, bool create, std::string& err) {
    const std::string name = std::string("/strata-ripc-") + tag + "-" + std::to_string(idx);
    const int fd = shm_open(name.c_str(), create ? (O_CREAT | O_RDWR) : O_RDWR, 0600);
    if (fd < 0) { err = "helper process: shared memory " + name + ": " + std::strerror(errno) + (create ? "" : " (is the helper server running?)"); return false; }
    if (create && ftruncate(fd, (off_t) kSize) != 0) { err = "helper process: ftruncate " + name + ": " + std::strerror(errno); ::close(fd); return false; }
    void* p = mmap(nullptr, kSize, PROT_READ | PROT_WRITE, MAP_SHARED, fd, 0);
    ::close(fd);
    if (p == MAP_FAILED) { err = "helper process: mmap " + name + ": " + std::strerror(errno); return false; }
    c.base = (uint8_t*) p;
    if (create) std::memset(p, 0, 4096);
    return true;
}

static Chan* client_chan(int device, std::string& err) {   // device = the helper's ordinal in the main process: CUDA1..8
    static Chan chans[8];
    static std::mutex mu;
    std::lock_guard<std::mutex> lock(mu);
    if (device < 1 || device > 8) { err = "helper process: CUDA" + std::to_string(device) + " is not a helper ordinal (1..8)"; return nullptr; }
    Chan& c = chans[device - 1];
    if (!c.base && !map_segment(c, client_tag(), device - 1, false, err)) return nullptr;
    return &c;
}

template <class F>
static bool call(Chan& c, uint32_t op, std::string& err, F&& on_blob) {
    Hdr* h = c.h();
    h->op = op;
    h->ok = 0;
    h->state.store(ST_REQ, std::memory_order_release);
    uint64_t spins = 0;
    auto t0 = std::chrono::steady_clock::now();
    for (;;) {
        const uint32_t s = h->state.load(std::memory_order_acquire);
        if (s == ST_REPLY) break;
        if (s == ST_NEED_BLOB) { on_blob(); h->state.store(ST_BLOB, std::memory_order_release); t0 = std::chrono::steady_clock::now(); }
        _mm_pause();
        if ((++spins & 0xFFFFF) == 0 && std::chrono::steady_clock::now() - t0 > std::chrono::seconds(300)) {
            err = "helper process: no answer for 300 s (op " + std::to_string(op) + ")";
            return false;
        }
    }
    h->state.store(ST_IDLE, std::memory_order_release);
    if (!h->ok) { err = std::string(h->err, strnlen(h->err, sizeof h->err)); return false; }
    return true;
}
static void no_blob() {}

struct IpcSource final : ExpertSource {   // the helper process's weight source: asks the main process for one expert at a time
    Chan& c;
    explicit IpcSource(Chan& ch) : c(ch) {}
    const uint8_t* blob(int64_t layer, int64_t expert) override {
        Hdr* h = c.h();
        h->a[10] = layer; h->a[11] = expert; h->a[12] = 0;
        h->state.store(ST_NEED_BLOB, std::memory_order_release);
        while (h->state.load(std::memory_order_acquire) != ST_BLOB) _mm_pause();
        return h->a[12] > 0 ? c.blob() : nullptr;
    }
};
}   // namespace ripc

// ---------------------------------------------------------------- main process (proxy) ----------------------------------------------------
bool RemoteExperts::ipc_preflight(int device, double& free_gib, std::string& err) {
    ripc::Chan* c = ripc::client_chan(device, err);
    if (!c) return false;
    if (!ripc::call(*c, ripc::OP_PREFLIGHT, err, ripc::no_blob)) return false;
    free_gib = c->h()->d[0];
    return true;
}

bool RemoteExperts::ipc_open(int device, int slots, int64_t layers, int64_t experts,
                             const std::vector<std::pair<int32_t, int32_t>>& ranked,
                             const ExpertCache& primary, ExpertSource& source,
                             std::vector<uint8_t>& claimed, std::string& err, bool auto_size) {
    ripc::Chan* c = ripc::client_chan(device, err);
    if (!c) return false;
    const auto& lay = strata::kernels::cpu::expert_layout();
    if (strata::kernels::cpu::hadamard_spec().any()) { err = "helper process: packs with a Hadamard fold are not supported"; return false; }
    if (claimed.size() != (size_t) layers * (size_t) experts || (lay.native ? 0 : lay.max_blob) > ripc::kSize - ripc::kBlob) {
        err = "helper process: unexpected model geometry";
        return false;
    }
    ripc::Hdr* h = c->h();
    {   // the expert layout, once per segment (the helper keeps the first one)
        ripc::LayWire w{lay.native ? 1 : 0, lay.n_layers, lay.n_expert, lay.version, lay.max_blob, lay.total,
                        (uint64_t) lay.fmt.size(), (uint64_t) lay.offset.size(), (uint64_t) lay.bytes.size()};
        uint8_t* p = (uint8_t*) c->ints();
        std::memcpy(p, &w, sizeof w); p += sizeof w;
        std::memcpy(p, lay.fmt.data(), lay.fmt.size() * sizeof(lay.fmt[0])); p += lay.fmt.size() * sizeof(lay.fmt[0]);
        std::memcpy(p, lay.offset.data(), lay.offset.size() * 8); p += lay.offset.size() * 8;
        std::memcpy(p, lay.bytes.data(), lay.bytes.size() * 8);
        if (!ripc::call(*c, ripc::OP_INIT, err, ripc::no_blob)) return false;
    }
    int32_t* ints = c->ints();
    int64_t n = 0;
    for (const auto& pair : ranked) {   // what the main card holds is not offered (the helper has no view of that cache)
        if (pair.first < 0 || pair.first >= layers || pair.second < 0 || pair.second >= experts) continue;
        if (primary.slot_of(pair.first, pair.second) >= 0) continue;
        ints[2 * n] = pair.first; ints[2 * n + 1] = pair.second; ++n;
    }
    std::memcpy(ints + 2 * n, claimed.data(), claimed.size());
    h->a[0] = slots; h->a[1] = layers; h->a[2] = experts; h->a[3] = auto_size ? 1 : 0; h->a[4] = n; h->a[5] = (int64_t) claimed.size();
    auto on_blob = [&] {
        const int64_t l = h->a[10], e = h->a[11];
        const uint8_t* b = source.blob(l, e);
        const uint64_t bytes = lay.native ? lay.blob_bytes(l) : lay.max_blob;
        if (b && bytes <= ripc::kSize - ripc::kBlob) { std::memcpy(c->blob(), b, (size_t) bytes); h->a[12] = (int64_t) bytes; }
        else h->a[12] = 0;
    };
    if (!ripc::call(*c, ripc::OP_OPEN, err, on_blob)) return false;
    const int64_t held = h->a[0];
    ipc_held_.assign((size_t) layers * (size_t) experts, 0);
    layers_present_.assign((size_t) layers, 0);
    for (int64_t i = 0; i < held; ++i) {
        ipc_held_[(size_t) ints[2 * i] * (size_t) experts + (size_t) ints[2 * i + 1]] = 1;
        layers_present_[(size_t) ints[2 * i]] = 1;
    }
    std::memcpy(claimed.data(), ints + 2 * held, claimed.size());
    ipc_ = c;
    device_ = device;
    n_expert_ = experts;
    ipc_resident_ = held;
    ipc_gib_ = h->d[0];
    q8s_slice_ = (int) h->a[1];
    ipc_pending_ = false;
    owned_.assign(CAP, 0);
    computed_ = launched_layers_ = 0;
    returned_bytes_ = full_row_bytes_ = 0;
    std::fprintf(stderr, "strata generate: CUDA%d runs in the helper process (STRATA_REMOTE_IPC, HomeAI patch 0021): %lld experts, slice %d\n",
                 device, (long long) held, q8s_slice_);
    return true;
}

void RemoteExperts::ipc_close() {
    auto* c = (ripc::Chan*) ipc_;
    std::string err;
    if (c) ripc::call(*c, ripc::OP_CLOSE, err, ripc::no_blob);
    ipc_ = nullptr;
    device_ = -1;
    ipc_held_.clear();
    layers_present_.clear();
    ipc_resident_ = 0;
    ipc_pending_ = false;
}

bool RemoteExperts::ipc_begin(int64_t layer, const float* x, const int32_t* ids, int64_t n_tok, int64_t k, const int32_t* kind,
                              const int32_t* primary_res, std::string& err) {
    struct Timer { double& acc; std::chrono::steady_clock::time_point t0 = std::chrono::steady_clock::now();
        ~Timer() { acc += std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count(); } } timer{ms_begin_};
    const int64_t n = n_tok * k;
    if (n <= 0 || n > CAP || n_tok > strata::kernels::kWindowMaxT || layer < 0 || (size_t) layer >= layers_present_.size()) {
        err = "CUDA" + std::to_string(device_) + " experts: invalid layer, routing width or window size";
        return false;
    }
    std::fill(owned_.begin(), owned_.begin() + n, 0);
    ipc_pending_ = false;
    if (!layers_present_[(size_t) layer]) return true;
    bool any = false;   // nothing routed here is held by the helper: no round trip
    const uint8_t* held = ipc_held_.data() + (size_t) layer * (size_t) n_expert_;
    for (int64_t i = 0; i < n && !any; ++i) any = ids[i] >= 0 && ids[i] < n_expert_ && held[ids[i]];
    if (!any) return true;
    auto& c = *(ripc::Chan*) ipc_;
    ripc::Hdr* h = c.h();
    std::memcpy(c.flt(), x, (size_t) n_tok * H * sizeof(float));
    int32_t* ints = c.ints();
    std::memcpy(ints, ids, (size_t) n * 4);
    if (kind) std::memcpy(ints + n, kind, (size_t) n * 4);
    if (primary_res) std::memcpy(ints + 2 * n, primary_res + (size_t) layer * (size_t) n_expert_, (size_t) n_expert_ * 4);
    h->a[0] = layer; h->a[1] = n_tok; h->a[2] = k; h->a[3] = kind ? 1 : 0; h->a[4] = primary_res ? 1 : 0;
    if (!ripc::call(c, ripc::OP_BEGIN, err, ripc::no_blob)) return false;
    std::memcpy(owned_.data(), ints, (size_t) n);
    ipc_pending_ = h->a[0] != 0;
    computed_ = h->a[1];
    return true;
}

bool RemoteExperts::ipc_finish(float* out, std::string& err) {
    if (!ipc_pending_) return true;
    ipc_pending_ = false;
    auto& c = *(ripc::Chan*) ipc_;
    ripc::Hdr* h = c.h();
    const auto w0 = std::chrono::steady_clock::now();
    if (!ripc::call(c, ripc::OP_FINISH, err, ripc::no_blob)) return false;
    ms_wait_ += std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - w0).count();
    const int64_t rows = h->a[0];
    const bool add = h->a[1] != 0;   // a later slice adds its partial rows to slice 0's (patch 0010)
    launched_layers_ = h->a[2];
    returned_bytes_ = (uint64_t) h->a[3];
    full_row_bytes_ = (uint64_t) h->a[4];
    const int32_t* orow = c.ints();
    const float* data = c.flt();
    for (int64_t i = 0; i < rows; ++i) {
        float* o = out + (size_t) orow[i] * H;
        const float* p = data + (size_t) i * H;
        if (add) { for (int64_t q = 0; q < H; ++q) o[q] += p[q]; }
        else std::memcpy(o, p, (size_t) H * sizeof(float));
    }
    return true;
}

// ---------------------------------------------------------------- helper process (server) -------------------------------------------------
void RemoteExperts::ipc_serve(int idx, void* base) {
    ripc::Chan c;
    c.base = (uint8_t*) base;
    ripc::Hdr* h = c.h();
    RemoteExperts re;
    std::vector<int32_t> pres;                          // the main card's residency table: only the launched layer's row is ever read
    std::vector<float> out((size_t) CAP * H, 0.f);
    uint64_t idle = 0;
    static std::mutex init_mu;
    static bool init_done = false;
    for (;;) {
        if (h->state.load(std::memory_order_acquire) != ripc::ST_REQ) {
            if (++idle > 4000000) usleep(200); else _mm_pause();   // spins while requests keep coming, naps when the main process is idle
            continue;
        }
        idle = 0;
        std::string err;
        bool ok = false;
        int64_t* a = h->a;
        int32_t* ints = c.ints();
        switch (h->op) {
        case ripc::OP_INIT: {
            std::lock_guard<std::mutex> lock(init_mu);
            if (!init_done) {
                ripc::LayWire w;
                const uint8_t* p = (const uint8_t*) ints;
                std::memcpy(&w, p, sizeof w); p += sizeof w;
                strata::kernels::cpu::ExpertLayout L;
                L.native = w.native != 0; L.n_layers = w.n_layers; L.n_expert = w.n_expert; L.version = (int) w.version;
                L.max_blob = w.max_blob; L.total = w.total;
                L.fmt.resize((size_t) w.n_fmt); std::memcpy(L.fmt.data(), p, L.fmt.size() * sizeof(L.fmt[0])); p += L.fmt.size() * sizeof(L.fmt[0]);
                L.offset.resize((size_t) w.n_off); std::memcpy(L.offset.data(), p, L.offset.size() * 8); p += L.offset.size() * 8;
                L.bytes.resize((size_t) w.n_bytes); std::memcpy(L.bytes.data(), p, L.bytes.size() * 8);
                strata::kernels::cpu::expert_layout_set(L);
                init_done = true;
                std::fprintf(stderr, "strata helper server: expert layout received (%lld layers x %lld experts, %s)\n", (long long) L.n_layers,
                             (long long) L.n_expert, L.native ? "native blobs" : "canonical blobs");
            }
            ok = true;
        } break;
        case ripc::OP_PREFLIGHT: {
            double g = 0;
            ok = RemoteExperts::preflight(idx, g, err);
            h->d[0] = g;
        } break;
        case ripc::OP_OPEN: {
            const int slots = (int) a[0];
            const int64_t layers = a[1], experts = a[2], n = a[4], csz = a[5];
            const bool auto_size = a[3] != 0;
            std::vector<std::pair<int32_t, int32_t>> ranked((size_t) n);
            for (int64_t i = 0; i < n; ++i) ranked[(size_t) i] = {ints[2 * i], ints[2 * i + 1]};
            std::vector<uint8_t> claimed((const uint8_t*) (ints + 2 * n), (const uint8_t*) (ints + 2 * n) + csz);
            ripc::IpcSource src(c);
            ExpertCache none;   // the main card's cache is the main process's: its experts were left out of `ranked` there
            ok = re.open(idx, slots, layers, experts, ranked, none, src, claimed, err, auto_size);
            if (ok) {
                int64_t held = 0;
                for (int64_t l = 0; l < layers; ++l)
                    for (int64_t e = 0; e < experts; ++e)
                        if (re.cache_.slot_of(l, e) >= 0) { ints[2 * held] = (int32_t) l; ints[2 * held + 1] = (int32_t) e; ++held; }
                std::memcpy(ints + 2 * held, claimed.data(), (size_t) csz);
                a[0] = held; a[1] = re.q8s_slice_;
                h->d[0] = re.cache_.gib();
                pres.assign((size_t) layers * (size_t) experts, -1);
                std::fprintf(stderr, "strata helper server: CUDA%d: %lld experts, %.2f GiB, slice %d\n", idx, (long long) held, re.cache_.gib(), re.q8s_slice_);
            }
        } break;
        case ripc::OP_BEGIN: {
            const int64_t layer = a[0], n_tok = a[1], k = a[2], n = n_tok * k;
            const int32_t* kind = a[3] ? ints + n : nullptr;
            const int32_t* pr = nullptr;
            if (a[4] && !pres.empty()) {
                std::memcpy(pres.data() + (size_t) layer * (size_t) re.n_expert_, ints + 2 * n, (size_t) re.n_expert_ * 4);
                pr = pres.data();
            }
            ok = re.begin(layer, c.flt(), ints, n_tok, k, kind, pr, err);
            if (ok) {
                const bool pending = !re.group_id_.empty();
                const int64_t computed = re.computed_;
                std::memcpy((uint8_t*) ints, re.owned_.data(), (size_t) n);
                a[0] = pending ? 1 : 0; a[1] = computed;
            }
        } break;
        case ripc::OP_FINISH: {
            const size_t rows = re.original_row_.size();
            for (size_t i = 0; i < rows; ++i) std::memset(out.data() + (size_t) re.original_row_[i] * H, 0, (size_t) H * sizeof(float));
            ok = re.finish(out.data(), err);
            if (ok) {
                float* dst = c.flt();
                for (size_t i = 0; i < rows; ++i) {
                    ints[i] = re.original_row_[i];
                    std::memcpy(dst + i * H, out.data() + (size_t) re.original_row_[i] * H, (size_t) H * sizeof(float));
                }
                a[0] = (int64_t) rows; a[1] = re.q8s_slice_ > 0 ? 1 : 0;
                a[2] = re.launched_layers_; a[3] = (int64_t) re.returned_bytes_; a[4] = (int64_t) re.full_row_bytes_;
            }
        } break;
        case ripc::OP_CLOSE:
            re.close();
            ok = true;
            break;
        default:
            err = "helper server: unknown request";
        }
        h->ok = ok ? 1 : 0;
        std::snprintf(h->err, sizeof h->err, "%s", err.c_str());
        h->state.store(ripc::ST_REPLY, std::memory_order_release);
    }
}

int RemoteExperts::ipc_server_main() {
    const char* tag = std::getenv("STRATA_REMOTE_SERVER");
    if (!(tag && tag[0])) return 2;
    g_ripc_server = true;
    int count = 0;
    if (cudaGetDeviceCount(&count) != cudaSuccess || count < 1) {
        std::fprintf(stderr, "strata helper server: no CUDA device is visible\n");
        return 1;
    }
    std::vector<std::thread> threads;
    for (int i = 0; i < count && i < 8; ++i) {
        ripc::Chan c;
        std::string err;
        if (!ripc::map_segment(c, tag, i, true, err)) { std::fprintf(stderr, "strata helper server: %s\n", err.c_str()); return 1; }
        threads.emplace_back(RemoteExperts::ipc_serve, i, (void*) c.base);
    }
    std::fprintf(stderr, "strata helper server: %d helper GPU(s) ready, tag %s (HomeAI patch 0021)\n", (int) threads.size(), tag);
    for (auto& t : threads) t.join();
    return 0;
}
}   // namespace strata::core
