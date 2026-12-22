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

| Configuration | pp512 | pp2048 | tg128 |
|---|---:|---:|---:|
| RTX 4000 alone | 104.1 | 104.1 | 21.7 |
| 4 x M10 + RTX 4000 (EP-4, 128K) | 181.7 | 204.8 | 49.2-50.4 |
| + K2200 as 5th expert rank (EP-5, 16K) | 408.8 | 551.0 | 54.6 / 53.5 |
| EP-5, 128K context | 357.0 | 459.6 | 54.1 / 53.1 |
| EP-5, 256K context (host KV) | 373.5 | 521.7 | 54.0 / 50.8 |

Tuned EP-4 (4 x M10 + RTX 4000) at longer prompts, where the tuning shows:

| Tuned EP-4 | Value |
|---|---:|
| 8192-token prefill | 491.4 tok/s (`prefill-491.35`) |
| 16384-token prefill | 468.5 tok/s |
| decode | 52.3 tok/s (`decode-52.29`) |

These are at M10s 37 W / RTX 4000 100 W / K2200 30 W; chunk 1024; long-context
optimizations (sm_75 indexer, fused top-k, KV gather overlap) add
+4.5% / +7.7% / +17% prefill at 8K / 32K / 87K prompts.  Best tag
`prefill-551-decode-54`.

## Launch commands

Environment:

```bash
STRATA_NC_PIN_HOST_ARENA=1 STRATA_NC_FP16_TC=1 STRATA_NC_PREFETCH_OVERLAP=1 STRATA_NC_MXFP4_TUNE=1 STRATA_NC_MXFP4_INT8=1 STRATA_NC_ROUTE_PLAN=<route-hist.csv> STRATA_NC_IDX_TC75=1 STRATA_NC_TOPK_FUSED=1 STRATA_NC_KV_OVERLAP=1 STRATA_NC_KV_LOOKAHEAD=1
```

Fastest (K2200 as expert, vision off):

```bash
build/nemochonk/strata-nemochonk --model <gguf> --gpus 1 --peer-device 1,2,3,4,5 --peer-direct 1 --vram-experts-gb -1 --ctx 16384 --chunk 1024 --bench --pp 512,2048 --tg 128
```

With vision on the K2200:

```bash
build/nemochonk/strata-nemochonk --model <gguf> --gpus 1 --peer-device 1,2,3,4 --peer-direct 1 --vram-experts-gb -1 --ctx 16384 --chunk 1024 --bench --pp 512,2048 --tg 128 --mmproj mmproj-Q8_0.gguf --mmproj-device 5
```

For 256K / 512K context add `--kv-host 1` and `--ctx 262144` / `--ctx 524288`.

`STRATA_NC_EXACT=1` selects the exact (non-lossy) path.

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
                               - N-way peer farm, width split (opt-in), host KV
                               - FP16-TC / int8 MXFP4 paths for Maxwell/Turing
                               - libmtmd CPU vision helper, C++ cross-platform monitor
configs/                       serve configs: EP-4 / EP-5 at 128K, 256K and 512K
                               (host KV), RTX only, plus Qwen4 (1M)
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
