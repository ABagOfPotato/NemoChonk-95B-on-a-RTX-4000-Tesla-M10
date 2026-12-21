# Build and run

## 1. Requirements

- Linux x86_64 (tested on Ubuntu), NVIDIA driver with CUDA 12.x support
- CUDA toolkit **12.6** (CUDA 13 drops Maxwell/Pascal)
- gcc / g++ **13**
- CMake >= 3.24 and Ninja
- A GPU of compute capability 7.5 (RTX 4000 here) and, for the M10 farm,
  Maxwell (sm_50) dies - the build below targets `50;75` together
- ~60 GB disk for the model, 92 GB RAM recommended (the 46 GiB host expert arena
  plus context)

## 2. Get the source

```bash
git clone https://github.com/Niko1221/Strata.git strata
cd strata
git checkout v0.2.35
git apply /path/to/patches/m10-peer-farm.patch
```

The patch adds the N-way peer expert farm (4+ GPUs), expert slicing, host-KV
streaming for 256K context, and the sm_50 fixes (double atomics and
system-scope atomics fallbacks).

## 3. Build

```bash
export CUDA_HOME=/usr/local/cuda-12.6        # or your toolkit
export CC=gcc-13 CXX=g++-13 CUDACXX=$CUDA_HOME/bin/nvcc CUDAHOSTCXX=g++-13

cmake -S engine -B build -G Ninja \
  -DCMAKE_BUILD_TYPE=Release \
  -DSTRATA_ENABLE_CUDA=ON \
  -DCMAKE_CUDA_ARCHITECTURES="50;75" \
  -DSTRATA_EXPERIMENTAL_SM60=ON \
  -DSTRATA_GEOMETRY=q4_lite \
  -DSTRATA_BUILD_TESTS=OFF \
  -DSTRATA_BUILD_NEMOCHONK=ON \
  -DCMAKE_CUDA_COMPILER="$CUDA_HOME/bin/nvcc" \
  -DCMAKE_C_COMPILER=gcc-13 -DCMAKE_CXX_COMPILER=g++-13

cmake --build build --target strata-nemochonk -j
```

The binary is `build/nemochonk/strata-nemochonk`.  The build prints a warning
about Maxwell (sm_50) being community-tested - that is expected.

## 4. Model

```bash
pip install -U huggingface_hub
hf download unsloth/NemoChonk-Nano-95B-A7B-Preview-GGUF \
  UD-Q4_K_XL/NemoChonk-Nano-95B-A7B-Preview-UD-Q4_K_XL-00001-of-00002.gguf \
  UD-Q4_K_XL/NemoChonk-Nano-95B-A7B-Preview-UD-Q4_K_XL-00002-of-00002.gguf \
  mtp-NemoChonk-Nano-95B-A7B-Preview-Q8_0.gguf \
  --local-dir models/nemochonk-nano-95b
```

For the serve wrapper, also build the tokenizer directory it reads:

```bash
python3 - <<'EOF'
import sys; sys.path.insert(0, "terminal/tools")
import nemochonk_tokenizer as t
t.convert_tekken("models/nemochonk-nano-95b/tokenizer/tekken.json",
                 "models/nemochonk-nano-95b/tokenizer-serve")
EOF
```
(tekken.json comes from `mistralai/NemoChonk-Nano-95B-A7B-Preview` or the Strata
pack; the GGUF embeds it too.)

## 5. Run the engine directly

RTX 4000 + the four M10s (128K context):

```bash
export LD_LIBRARY_PATH=$CUDA_HOME/lib64
export CUDA_DEVICE_ORDER=PCI_BUS_ID
export STRATA_NC_PIN_HOST_ARENA=1
export CUDA_VISIBLE_DEVICES=<rtx-uuid>,<m10-0-uuid>,<m10-1-uuid>,<m10-2-uuid>,<m10-3-uuid>

build/nemochonk/strata-nemochonk \
  --model models/nemochonk-nano-95b/UD-Q4_K_XL/NemoChonk-Nano-95B-A7B-Preview-UD-Q4_K_XL-00001-of-00002.gguf \
  --ctx 131072 --gpus 1 --peer-device 1,2,3,4 --peer-direct 1 \
  --vram-experts-gb -1 --kv q8_0 \
  --prompt "Hello" --gen 16
```

For **256K context** add `--ctx 262144 --kv-host 1` (the KV lives in pinned host
RAM, a 32 MiB VRAM window per DSA layer).  `--kv-host` cannot be combined with
`--elastic`.

RTX 4000 alone: drop the peer flags and use `--gpu-ids 0` with only the RTX in
`CUDA_VISIBLE_DEVICES`.

Useful extras: `--bench --pp 512,2048 --tg 128` for the benchmark table,
`--mtp 1 --mtp-gguf <mtp.gguf> --mtp-depth 2` for speculative decoding,
`--port 8080` for the built-in OpenAI HTTP server.

For long prompts `--chunk 1024` is the measured optimum.  Two more opt-in
switches: `STRATA_NC_ROUTE_PLAN=<csv>` reads a routing histogram written by
`STRATA_NC_ROUTE_HIST=1` runs (the decode promote threshold then defaults to
16), and `STRATA_NC_EXACT=1` disables the two non-bit-exact flags
(`STRATA_NC_MXFP4_INT8`, `STRATA_NC_FP16_TC`) while keeping the exact-by-design
ones.

## 6. Serve with the wrapper and monitor

`configs/` has ready serve configs (adjust the paths, UUIDs and ports):
`serve-nemochonk-ep4.json` (128K), `serve-nemochonk-ep4-256k.json` (256K host
KV), `serve-nemochonk-ep5.json` (EP-5 128K), `serve-nemochonk-ep5-256k.json`
(EP-5 256K host KV), `serve-nemochonk-rtx.json` (RTX only).

```bash
PYTHONPATH=terminal nohup $VENV/bin/python -m serve.server \
  --engine strata --config configs/serve-nemochonk-ep4.json \
  --host 0.0.0.0 --port 5301 --no-api-key > logs/serve.log 2>&1 &
```

`tools/gpu-monitor.py` is the monitoring page (port 8090): GPU/RAM stats, live
request panels for both servers, and Start/Stop controls; `tools/strata-ctl.sh`
is the launcher it drives through systemd (`strata-control@<preset>.service`,
presets `solo`, `helper`, `nc-ep4-128k`, `nc-ep4-256k`, `nc-rtx`).  Install both
under `/usr/local/sbin/`, whitelist the unit names in sudoers, and enable
`gpu-monitor.service`.

## Notes

- The Tesla M10 package reports no GPU-to-GPU peer access, so the engine stages
  activations through pinned host memory.  That is normal and does not stop the
  expert farm from working.
- The 4 M10 dies share one PCIe uplink, so aggregate host bandwidth does not
  scale with the number of dies.
- Width-splitting experts across dies was measured slower than whole-expert
  assignment on this hardware; see `docs/PEER-FARM-PLAN.md`.
