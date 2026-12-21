# Peer farm: N-way expert tier for `strata-nemochonk`

Goal: run the dense trunk on the primary GPU (RTX 4000) and hold the routed experts on the other
GPUs (4x Tesla M10), computing them in parallel.  Today the engine supports one peer only.

## What exists (EP-2)

- `PeerCtx` (`nc_engine.cu:515`): per-peer streams, rings, packets, mailbox, mapped-latent buffers.
- `Impl::peer` (`nc_engine.cu:988`): the single peer instance; `peer_direct_signal` flag.
- Slot assignment: `nc_assign_vram_peer_slots` (`nc_engine.hpp:380`), called from
  `load_moe_experts_placed` (`nc_engine.cu:1349` GGUF path, `:1909` safetensors path); each MoE layer
  keeps `peer_expert_to_slot` / `peer_slot_to_expert` and `d_peer_expert_pool`.
- Per-MoE dispatch: `MoeDispatchPlan` (`nc_engine.cu:2230`), packet fill (`:2400`), async peer launch
  (`:2666`), direct-signal release (`:2762`), combine in `finish_moe_routed` (`:2795`).

## Done on this branch

- `peer-farm-step-1-planner`: `PeerPlan` and `peer_plan_owner` are N-rank (capacity-weighted
  heat placement).  EP-2 output is bit-identical.  (This planner is used by the `ncx` executable;
  the serve engine has its own slot code.)

## Steps

1. `Impl::peer` -> `std::vector<std::unique_ptr<PeerCtx>> peers`; set up one PeerCtx per device
   from `--peer-device` (CSV).  Keep `direct_` only for `peers.size() == 1` at first.
2. Slot assignment across N pools: extend `nc_assign_vram_peer_slots` to a vector of capacities;
   per layer keep a rank per expert (`peer_expert_to_rank`) beside the slot; upload each rank's
   shard on its device.
3. `MoeDispatchPlan`: the peer fields become per-rank arrays (`peer_pkt_slot[r]`, `n_peer_tasks[r]`,
   `peer_out_slot[r]`, `peer_wait_seq[r]`); the packet fill loops the ranks.
4. Launch block: wrap the peer launch in a rank loop (each rank has its own stream); the combine
   loops ranks in fixed order to keep results deterministic.
5. Regression gate: EP-2 must reproduce the current numbers (pp ~92, tg ~28 at the same flags),
   then EP-3/EP-4 on the M10s, then measure.
6. Later: width split (each rank computes a row slice of every expert) - the partial down rows are
   summed across ranks; the Q8 helper patches are the pattern.

## Notes

- No P2P between the RTX 4000 and the M10s (`P2P=0`): the staged path (pinned host rings) is the one
  that runs here; direct signalling works through the sm_50 atomic fallback.
- Address one M10 at a time while testing (one visible device), the others stay with the Qwen farm.


## Width split (implemented, opt-in: `--peer-width-split 0|1|2`, default 0)

Code: `width-split-engine-*` and `width-split-host-tier-*` commits on `peer-farm`.  Off = the whole-expert path exactly as before
(the flag only reaches code guarded by `MoeLayerWeights::width_split` / `ws_on`).

What is implemented:
- `ExpertBytes` slice helpers: w1 packed/scale `(i1-i0)*(L>>1)`, `(i1-i0)*(L>>5)`, w2 packed/scale
  `L*((i1-i0)>>1)`, `L*((i1-i0)>>5)`; a peer slot holds exactly one rank slice (`ws_slot_eb`).
- Bounds: `nc_peer_slice_bounds(r, N, I)` = `r*I/N`, `(r+1)*I/N` rounded down to 32 rows, last rank
  ends at `I`; empty rank slices are allowed (rank gets no slots).
- Assignment: the primary pool is untouched (the existing planner runs first).  The peer-owned set is
  the experts that planner put on peers; `nc_assign_peer_slices` gives every peer rank those experts
  hottest-first up to its slice capacity (byte budget / slice bytes, so ~N x more experts per rank).
  Experts past a rank's capacity, or not held by every rank, are host-tiered.
- Dispatch: for a routed pair of a peer-owned expert that is resident on EVERY rank, one task is
  enqueued on each rank (same token/weight, that rank's slot + bounds).  Otherwise the whole expert
  takes the existing host path in mode 1 - never a partial sum, so no double counting.  Primary-owned
  experts are dispatched exactly as before.
- Launch: each rank runs `nc_mxfp4_experts_gpu_batched` for its slice.  The slot is compact
  (`w2` rows are `(i1-i0)` wide, not `I`), while the kernel's w2 row stride is `inter_dim`, so the
  kernel is launched as a local tensor of width `i1-i0` (`inter_dim = i1-i0`, `inter_lo = 0`,
  `inter_hi = i1-i0`).  w1 rows are the slice rows with the full latent width.
- Combine: each rank's partial latent stays in its own landing buffer; the primary adds rank
  partials into the routed latent in ascending rank order (same combine loop as EP-N, deterministic).

### Host-tier slicing (`--peer-width-split 2`)

Mode 2 keeps every mode 1 decision for resident experts and replaces the CPU host fallback for
MXFP4 experts:
- Slice resident on every rank: the mode 1 sliced GPU path runs unchanged.
- Whole expert resident on one rank (non-width-split layers, e.g. K-quant): the whole-expert peer
  path runs unchanged.
- Not resident on every rank: each rank that does hold the slice uses its slot; every missing rank
  (including all ranks when none holds it, and experts no peer owns) copies its 32-aligned slice
  range from the pinned host expert arena into a per-rank staging buffer (`PeerCtx::h_ws_stage` /
  `d_ws_stage`, `WS_STAGE_SLOTS` slices), streams it H2D on the rank's stream and runs the same
  sliced MXFP4 batched kernel at its local width.  A partial latent therefore always covers all
  ranks; the primary still sums rank partials in ascending rank order.  More staged experts than
  slots are launched in chunks that accumulate into the rank's partial.
- The CPU whole-expert path remains for non-MXFP4 host experts and for layers where width split is
  off (K-quant / S_K).

Limits (still whole-expert when the flag is on):
- Only MXFP4 expert layers.  K-quant and S_K layers keep the existing whole-expert peer path.
- The peer slice always runs the batched kernel (no grouped/TC peer kernel); the primary still uses
  grouped/TC as before.
- GGUF MXFP4 slices are cut from a full expert read at load time (correct, extra load IO).
- Host fallback is the whole-expert CPU path in modes 0/1; mode 2 slices MXFP4 host-tier experts
  across the peer ranks (K-quant / S_K host experts still use the CPU path).

## Width split (original design note)

Each rank computes a 32-aligned row range [i0, i1) of the intermediate dim for every
expert it holds, instead of whole experts.

Kernel facts (`nc_kernels.cu`):
- `k_mxfp4_w1_act_batched` (around 3860): `row = blockIdx.x * 16 + sub_wid`, w1 pointer
  `grp.w1_packed + row * (latent_dim >> 1)`, scale `row * n_blocks` - a row slice is
  a pointer offset plus a grid bound.
- `k_mxfp4_w2_accum_batched` (3900): `wp = w2_ptrs[task] + row * (inter_dim >> 1)`,
  `sp = s2_ptrs[task] + row * n_blocks` with `n_blocks = inter_dim >> 5` - a slice is
  `i0 >> 1` bytes into each latent row, `i0 >> 5` scale blocks, `(i1 - i0) >> 5` blocks
  in the K loop, and the local `inter_in` scratch indexed from 0.
- So: add `int inter_lo, int inter_hi` to `nc_mxfp4_experts_gpu_batched` (default full
  range), offset the w1/w2 bases, bound the w1 grid to the slice, and shorten the w2 K
  loop. The block scale layout stays untouched (32-element blocks align with the slice).

Engine side (design):
- Every rank holds a slice of EVERY expert; the owner table goes away. Per rank, a
  slot holds one expert's slice (`eb.total() / N` bytes), so a rank's pool covers 4x
  as many expert slices as today (e.g. ~336/512 of every expert on an 8 GB M10).
- Packet fill enqueues a task per rank for every routed pair (4x tasks, 1/4 width each).
- Combine: each rank writes its partial latent to its own landing buffer; the primary
  sums them in ascending rank order (deterministic), never via cross-rank atomics.
- Host tier: slices that are not resident stream from the pinned host arena (implemented in mode 2).


## Host-KV scope (256K on EP-4)

Problem: at `--ctx 262144` the RTX 4000 (all 40 dense blocks + CUDA context) has no room
for the DSA KV arena - `cudaMalloc(816 MiB) failed on GPU 0`. 128K works (0.45 GiB per die).

Option: `--kv-host 0|1` (opt-in) - keep the DSA K/V cells of each layer in pinned host RAM
and stream the active window to VRAM per step, like the main engine's `--kv-resident N`
(whole K/V in pinned RAM, N cells resident).

Why it should be cheap here:
- DSA attention reads only the top-k (2048) keys per layer per token. 8 DSA layers x 2048
  keys x 256 dims x ~1 byte (q8_0) = ~4 MiB per token, about 0.35 ms at PCIe 3.0 rates
  against ~20 ms per decode token - a few percent, not a large drop.
- Prefill writes the prompt's KV once (a few GiB over the link, one-time).
- The KV is tiny for this model (8 DSA layers, 1 KV head): 128K is 0.45 GiB per die.

Work items:
1. KV arena: a pinned host ring per DSA layer + a VRAM window; allocation and sizing in the
   GpuCtx setup, a new `NcKvType`-independent option.
2. Streaming: async H2D of the active window before a layer's attention, D2H of new cells
   after; event-ordered on the compute stream, overlapped where possible.
3. Attention kernels read the window with a cell base (the existing kernels already take a
   ring and slot arithmetic; the window adds an offset).
4. Interplay: off with `--elastic` (or documented), off with the pipeline for now, works on
   EP-4 and single GPU.
5. Benchmark gate: EP-4 256K host-KV vs EP-4 128K VRAM-KV; keep it only if decode is within
   a few percent.

Risks: q8_0 KV layout, the DSA indexer also reading KV, and PCIe staging without P2P
(normal on this box).  Effort: medium (days), mostly in nc_engine KV setup and the DSA
attention path.


## Measured route plans (multi-prompt aggregation)

`STRATA_NC_ROUTE_HIST=<csv>` writes the prefill routing histogram (`layer,expert,count,peer`) and
`STRATA_NC_ROUTE_PLAN=<csv>` reads it back as the placement heat. Only the counts are used and
duplicate rows sum, so concatenating several prompts' histograms is already a valid plan.

Collected on EP-5 with the tuned flags (`tests/nc-env.sh`), `--prompt` + `--gen 1`, 28 MoE layers,
CSVs under `/mnt/nvme/tesla-m10-llm/results/`:

| prompt | tokens | histogram |
|---|---:|---|
| engine source (code) | 8696 | `route-hist-code.csv` |
| docs prose | 8298 | `route-hist-prose.csv` |
| generated JSON records (structured) | 8202 | `route-hist-structured.csv` |
| prose doubled (16K) | 16595 | `route-hist-prose16k.csv` |

Aggregates: `route-plan-multi.csv` is the plain concatenation; `route-plan-multi-eq.csv` first
normalizes every prompt to 8192 tokens so the 16K prompt does not carry 40% of the weight.

`--bench --pp 8192 --tg 8 --chunk 1024`, mean tok/s over 2 runs:

| plan | pp8192 (bench prompt) | held-out SQL 8036 tok | prose 8298 tok |
|---|---:|---:|---:|
| default (STRP prior) | 212.1 | 202.8 | - |
| single prompt (`route-hist-pp8192.csv`) | **311.9** | 213.3 | 219.8 |
| multi prompt (plain sum) | 232.6 | 200.0 | - |
| multi prompt (equal weight) | 225.5 | **216.7** | **231.8** |

The single-prompt plan stays canonical: the plain-sum aggregate is 25% slower on the pp8192 bench,
and the equal-weight aggregate - 1.6% faster on the held-out SQL prompt and 5.5% faster on prose -
still loses 28% on the bench prompt. Enable a plan with
`STRATA_NC_ROUTE_PLAN=/mnt/nvme/tesla-m10-llm/results/<plan>.csv`; `prefill-323.68` is the
single-prompt checkpoint.
