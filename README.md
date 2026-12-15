# vLLM-Ascend Hot-Swap (Python / Triton + Native AscendC `.so`)

Zero-invasion hot-swap toolkit for `vllm-ascend` (V2 Model Runner) on Ascend NPUs (verified on Ascend 950DT / CANN 9.3, zero modification to upstream `vllm` / `vllm-ascend` source trees, zero Megakernel dependency).

## Capabilities

1. **Track 1 — vLLM-Ascend 3-Tier Hot-Swap (Root Directory)**
   - `orsi_vllm_entrypoint.py`: Attaches authenticated `/orsi/control` RPC endpoint without patching `api_server.py`.
   - `orsi_vllm_worker.py`: `RSIWorkerExtension` — 28-layer `CustomOp._forward_method` instance rebinding, `linecache` + isolated `hot_sources/` Triton-Ascend hot-compile, safe MRO `ACLGraph` global pool rebuild, and LIFO `revert`.
   - `sitecustomize.py` + `hot_hook_utils.py`: Opt-in Tier-1A scheduler hot-update hook (`OPEN_RSI_SPIKE_ENABLE_SCHED_HOOK=1`) and reversible call-counter utilities.
   - `verify_3tier_hotswap.py`, `verify_npu_ipc_demo.py`, `test_control_plane_0npu.py`: End-to-end verification & 0-NPU unit tests.

2. **Track 3 — VA-Baseline Native AscendC `.so` Hot-Swap (`va_ascendc_hotswap/`)**
   - `va_worker.py`: `VAWorker(RSIWorkerExtension)` — rebinds `AscendSiluAndMul.forward_oot` directly to versioned AscendC `.so` and recaptures 4-bucket `ACLGraph` while keeping `TASK_QUEUE_ENABLE=1`.
   - `native.py` + `binding.cpp` + `swiglu.asc` + `build.sh`: Offline `bisheng -x asc` compilation + `OpCommand::SetCustomHandler` + immutable SHA-256 manifest + pinned handles.
   - `verify.py` + `test_0npu.py`: Live single-card verification & 0-NPU unit tests.

## Prerequisites on Target Machine

- Ascend NPU with CANN (`source <CANN>/set_env.sh`, `bisheng` available for native AscendC track).
- `vllm` + `vllm-ascend` (V2 Model Runner) + `torch_npu`.
- Local model weights directory (e.g. `Qwen2.5-7B-Instruct`).
- Executable cache path (e.g. `/tmp/...`; avoid `noexec` `/dev/shm` for Triton `.so` caches).

## Quick Start

### 1. 0-NPU Offline Self-Check
```bash
PYTHONPATH=$PWD:$PWD/va_ascendc_hotswap:$PYTHONPATH \
OPEN_RSI_SPIKE_ENABLE_SCHED_HOOK=1 \
python3 test_control_plane_0npu.py

python3 va_ascendc_hotswap/test_0npu.py
```

### 2. Zero-Invasion Serving Launch (Track 1: Python / Triton)
```bash
export ASCEND_RT_VISIBLE_DEVICES=0
export VLLM_USE_V2_MODEL_RUNNER=1
export OPEN_RSI_SPIKE_ENABLE_SCHED_HOOK=1
export OPEN_RSI_CONTROL_TOKEN="replace-me"
export OPEN_RSI_ENGINE_GENERATION="gen-01"
export OPEN_RSI_V12_CMD_DIR="/tmp/vllm_ascend_hotswap_cmd"
export PYTHONPATH="$PWD:$PYTHONPATH"

python3 -m orsi_vllm_entrypoint \
  --model /path/to/Qwen2.5-7B-Instruct \
  --dtype bfloat16 \
  --worker-extension-cls orsi_vllm_worker.RSIWorkerExtension \
  --compilation-config '{"mode":0,"cudagraph_mode":"FULL_DECODE_ONLY","cudagraph_capture_sizes":[1,2,4,8]}' \
  --port 31888
```

### 3. Single-Card Automated Verification (Track 1: Tier-1 + Tier-2)
```bash
python3 verify_3tier_hotswap.py \
  --phase tier12 \
  --model-path /path/to/Qwen2.5-7B-Instruct \
  --device0 0 \
  --devices-tp2 "" \
  --port 31888 \
  --output-json ./results_tier12.json
```

### 4. Single-Card Automated Verification (Track 3: Native AscendC `.so` in ACLGraph)
```bash
# Override NPU_ARCH if not on Ascend 950DT (default: dav-3510)
export ASCEND_RT_VISIBLE_DEVICES=0
BUILD_DIR=/tmp/va_ascendc_build
rm -rf "$BUILD_DIR"
bash va_ascendc_hotswap/build.sh "$BUILD_DIR"
python3 va_ascendc_hotswap/native.py "$BUILD_DIR"
python3 va_ascendc_hotswap/verify.py "$BUILD_DIR" \
  --model-path /path/to/Qwen2.5-7B-Instruct \
  --port 31888
```
