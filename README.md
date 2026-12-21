# NemoChonk 95B on a RTX 4000 + Tesla M10

Running **Mistral 5 Nano - NemoChonk 95B-A7B** (95.2B total, 6.7B active, MXFP4
experts) on a Quadro **RTX 4000 (8 GB, sm_75)** with a single **Tesla M10** which has four dies
(4 x 8 GB, GM107, sm_50) and 92 GB of system RAM, using the
[Strata](https://github.com/Niko1221/Strata) native engine.

The RTX 4000 runs the dense trunk, attention, KV cache, router and shared
experts; the four M10 dies hold disjoint expert sets in parallel
(expert-parallel "peer farm") and stream the rest from pinned host RAM.  The
model's DSA KV is small (8 sparse-attention layers, one KV head), so a 256K
context fits in host memory with a 32 MiB VRAM window per layer
(`--kv-host 1`).

Pixtral vision runs on the CPU from a quantized mmproj projector (Q8_0), so it
takes no VRAM from the expert farm.

## Hardware

| Part | Spec |
|---|---|
| Primary GPU | Quadro RTX 4000, 8 GB, sm_75 |
| Expert GPUs | 4 x Tesla M10 dies, 8 GB each, GM107, sm_50 |
| Extra expert GPU | Quadro K2200, 4 GB, GM107, sm_50 (capped at 37 W) |
| CPU | Xeon E5-2680 v3 (12 cores / 24 threads) |
| RAM | 92 GB |
| Model | `unsloth/NemoChonk-Nano-95B-A7B-Preview-GGUF` `UD-Q4_K_XL` (53.4 GB) + MTP `Q8_0` |

## Results

Benchmark: prefill 512 / 2048 tokens and 128-token decode, 2 reps each,
medians, tok/s.  Same model, same engine build, same box.  Ranges are min-max
across repeated runs.

| Configuration | pp512 | pp2048 | tg128 |
|---|---:|---:|---:|
| RTX 4000 alone | 104.1 | 104.1 | 21.7 |
| 4 x M10 + RTX 4000 (whole-expert EP-4) | 181.7 | 204.8 | 49.2-50.4 |
| + K2200 as a 5th expert rank (EP-5) | 194.1 | 235.1 | 52.8-53.5 |
| + tuned stack (current best) | **365-388** | **462-464** | **51-54** |

Power limits for the tuned-stack rows: the Tesla M10s ran at **37 W** and the Quadro RTX 4000 at **100 W** (Quadro K2200 30 W); the earlier EP-4/EP-5 rows were measured at the original 37 W / 125 W limits.

**Improvement over the RTX 4000 alone**: about **2.4x** decode and **~4x**
long-prefill throughput.  At 8192-token prompts the tuned stack reaches
**476.8 tok/s** (chunk sweep) and **491.4 tok/s** (`prefill-491.35` tag); the
latest decode checkpoint is `decode-52.29`.

For reference, splitting the same model over the 4 M10 dies alone (pipeline
across the dies, no RTX) gives only ~31 tok/s prefill and ~8.9 tok/s decode -
the RTX 4000 doing the dense work is what makes the M10 farm pay off.

MTP (speculative head) is optional: +3-4% decode at depth 2 (71-76% draft
acceptance) but -8-9% prefill because the head takes expert VRAM.

## Launch parameters for the current best scores

Environment:

```bash
STRATA_NC_PIN_HOST_ARENA=1 STRATA_NC_FP16_TC=1 STRATA_NC_PREFETCH_OVERLAP=1 STRATA_NC_MXFP4_TUNE=1 STRATA_NC_MXFP4_INT8=1 STRATA_NC_ROUTE_PLAN=/mnt/nvme/tesla-m10-llm/results/route-hist-pp8192.csv
```

Command:

```bash
build/nemochonk/strata-nemochonk --model <gguf> --gpus 1 --peer-device 1,2,3,4 --peer-direct 1 --vram-experts-gb -1 --ctx 16384 --chunk 1024 --bench --pp 512,2048 --tg 128
```

Notes:

- `--chunk 1024` is optimal (measured chunk sweep).
- The route-plan CSV comes from `STRATA_NC_ROUTE_HIST=1` runs, which write the
  per-layer/per-expert routing counts that `STRATA_NC_ROUTE_PLAN` reads back as
  placement heat.
- The decode promotion threshold defaults to 16 when a route plan is loaded
  (3 without one; `--promote` overrides it).

## Exactness

`STRATA_NC_EXACT=1` disables the two non-bit-exact flags - `STRATA_NC_MXFP4_INT8`
(q8 activations) and `STRATA_NC_FP16_TC` (accumulation order) - and keeps the
exact-by-design optimizations (`STRATA_NC_MXFP4_TUNE`, `STRATA_NC_PREFETCH_OVERLAP`,
`STRATA_NC_ROUTE_PLAN`).

The engine is nondeterministic run-to-run at the EP-5 stack level.  All
optimizations are opt-in: with no flags set, the default path is unchanged.

## What is in this repository

```
patches/m10-peer-farm.patch     the M10 peer-farm changes on top of Strata v0.2.35
configs/                       serve configs: EP-4/EP-5 at 128k and 256k host KV, RTX only
tools/gpu-monitor.py           the monitoring web page (GPU/RAM/live requests + start/stop)
tools/strata-ctl.sh            server launcher used by the monitor
docs/PEER-FARM-PLAN.md         design notes: N-way peer farm, width split, host KV
```

See [BUILD.md](BUILD.md) for build and run instructions.

## References

- [Strata](https://github.com/Niko1221/Strata) - the native engine this project patches (upstream `v0.2.35`)
- [RubenTorney/Strata, `feat/nemochonk-nano-95b`](https://github.com/RubenTorney/Strata/tree/feat/nemochonk-nano-95b) - reference NemoChonk implementation studied for the engine's behaviour
- [Mistral 5 Nano NemoChonk 95B-A7B](https://huggingface.co/mistralai/NemoChonk-Nano-95B-A7B-Preview) - the model (Mistral AI)
- [NemoChonk-Nano-95B-A7B-Preview-GGUF](https://huggingface.co/unsloth/NemoChonk-Nano-95B-A7B-Preview-GGUF) - the `UD-Q4_K_XL` weights and MTP head we run (Unsloth)

## Credits

The engine is Strata by Niko1221 and contributors (MIT).  This repository
contains patches against upstream `v0.2.35` plus configuration and tooling; the
model is Mistral 5 Nano NemoChonk by Mistral AI, quantized by Unsloth.
