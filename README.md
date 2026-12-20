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
medians, tok/s.  Same model, same engine build, same box.

![Speed comparison](images/bench.png)

| Configuration | pp512 | pp2048 | tg128 |
|---|---:|---:|---:|
| RTX 4000 alone | 104.1 | 104.1 | 21.7 |
| 4 x M10 + RTX 4000, 128K context | 179.4 | 192.0 | **51.1** |
| 4 x M10 + RTX 4000, 256K context (host KV) | 186.9 | 198.5 | 49.2 |
| 4 x M10 + K2200 + RTX 4000, 128K context | **194.1** | **235.1** | **53.2** |

**Improvement over the RTX 4000 alone**: about **2.4x** decode throughput and
**1.8-2.3x** prefill, with 96-97% of expert lookups served from VRAM and the
host expert arena down to ~15 GiB.  The best configuration (extra K2200 expert
GPU, EP-5) reaches 194.1 / 235.1 tok/s prefill and 53.2 tok/s decode, versus
104.1 / 104.1 / 21.7 for the RTX 4000 alone.  The 256K host-KV mode costs ~4%
decode and no prefill speed at these prompt lengths, for double the context.

For reference, splitting the same model over the 4 M10 dies alone (pipeline
across the dies, no RTX) gives only ~31 tok/s prefill and ~8.9 tok/s decode -
the RTX 4000 doing the dense work is what makes the M10 farm pay off.

MTP (speculative head) is optional: +3-4% decode at depth 2 (71-76% draft
acceptance) but -8-9% prefill because the head takes expert VRAM.

## What is in this repository

```
patches/m10-peer-farm.patch     the M10 peer-farm changes on top of Strata v0.2.35
configs/                       serve configs: M10+RTX 128k, M10+RTX 256k, RTX only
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

