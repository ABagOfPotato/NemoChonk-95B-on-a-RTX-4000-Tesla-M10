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
