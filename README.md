# vLLM-Ascend Hot-Swap (Python / Triton / CaMem + Native AscendC `.so`)

Zero-invasion hot-swap toolkit for `vllm-ascend` (V2 Model Runner) on Ascend NPUs (verified on Ascend 950DT / CANN 9.2–9.3, zero modification to upstream `vllm` / `vllm-ascend` source trees, zero Megakernel dependency).

---

## 最简洁的 Prompt 使用方法（直接发给 Coding Agent）

### 极简一句版（推荐）
```text
克隆 https://github.com/grandolantow/vllm-ascend-hotswap，阅读 README.md，先跑通 0-NPU 离线单测（python3 test_standalone_0npu.py），再用它的 orsi_vllm_entrypoint + RSIWorkerExtension 无侵入拉起我当前环境里的 vllm-ascend 服务，并通过 /orsi/control 验证一次调度参数热改（hot_sched/revert_sched）和一次算子代码热替+回退（hot_code/revert），输出实测耗时与验证结果。
```

### 标准接入与评测版（含 `HotSwap-Bench` 验证）
```text
请帮我在当前昇腾环境接入 https://github.com/grandolantow/vllm-ascend-hotswap：
1. 克隆仓库并先执行 `python3 test_standalone_0npu.py` 和 `python3 va_ascendc_hotswap/test_0npu.py` 确认控制面健康；
2. 按 README 的环境变量与 `python3 -m orsi_vllm_entrypoint --worker-extension-cls orsi_vllm_worker.RSIWorkerExtension` 无侵入拉起本地模型服务（不要改动上游 vllm / vllm-ascend 源码）；
3. 通过 `/orsi/control` 验证：Tier-1 调度热改+回退（`hot_sched` / `revert_sched`）、Tier-2 代码热替+ACLGraph重录+真实推理命中统计（`hot_code` / `get_stats` 核对 `infer_call_counts` / `revert`），以及可选 Tier-3 `sleep` / `wake_up`；
4. 如需标准化防作弊基准评分，可配合 https://github.com/grandolantow/hotswap-bench 跑 `smoke` / `GB04` / `GB11` / `GB14`。
```

---

## Capabilities

1. **Track 1 — vLLM-Ascend 3-Tier Hot-Swap (Root Directory · Hardened Core)**
   - `orsi_vllm_entrypoint.py`: Attaches authenticated `/orsi/control` RPC endpoint without patching `api_server.py`; supports `hot_sched` / `get_sched` / `revert_sched` / `commit_sched`, `hot_code` / `revert` / `commit`, `reset_stats` / `freeze_stats` / `get_stats`, `sleep` / `wake_up` / `is_sleeping`, `flush_cache`, `profile_start` / `profile_stop`, and `--headless` DP/TP workers.
   - `orsi_vllm_worker.py`: `RSIWorkerExtension` — live `CustomOp._forward_method` instance rebinding, `linecache` + isolated `hot_sources/` Triton-Ascend hot-compile, safe ACLGraph release/pool rebind/recapture (`release_graphs` + `AclGraphSleepWakeupManager.sleep` + `reset_global_graph_pool` + `capture_model`), multi-rank TP=2 fault convergence, read-only execution telemetry, and LIFO `revert`.
   - `sitecustomize.py` + `hot_hook_utils.py`: Opt-in Tier-1A scheduler hot-update hook (`OPEN_RSI_SPIKE_ENABLE_SCHED_HOOK=1`) with snapshot/revert/commit, `MTP` dynamic lookup refresh, vLLM `finish(..., *args, **kwargs)` (`is_stale`) compatibility, and separate `capture` vs `infer` call counters (`_CAPTURE_CALL_COUNTS` / `_INFER_CALL_COUNTS`).
   - `turbo_camem.py` + `cann_allgather_guard.py`: Opt-in (`OPEN_RSI_TURBO_SLEEP_SHADOW=1`) hardened CaMem immutable-weight shadow registry for fast `sleep`/`wake_up` standby switching, plus standalone TP2 CANN AllGather `EI0006` workaround & Dynamic SD ACLGraph eager-hole fix.
   - `test_standalone_0npu.py`, `test_control_plane_0npu.py`, `verify_3tier_hotswap.py`, `verify_npu_ipc_demo.py`: Zero-dependency offline tests, container control-plane tests, and live NPU verification scripts.

2. **Track 3 — VA-Baseline Native AscendC `.so` Hot-Swap (`va_ascendc_hotswap/`)**
   - `va_worker.py`: `VAWorker(RSIWorkerExtension)` — rebinds `AscendSiluAndMul.forward_oot` directly to versioned AscendC `.so` and recaptures 4-bucket `ACLGraph` while keeping `TASK_QUEUE_ENABLE=1`.
   - `native.py` + `binding.cpp` + `swiglu.asc` + `build.sh`: Offline `bisheng -x asc` compilation + `OpCommand::SetCustomHandler` + immutable SHA-256 manifest + pinned handles.
   - `verify.py` + `test_0npu.py`: Live single-card verification & 0-NPU unit tests.

## Prerequisites on Target Machine

- Ascend NPU with CANN (`source <CANN>/set_env.sh`, `bisheng` available for native AscendC track).
- `vllm` + `vllm-ascend` (V2 Model Runner) + `torch_npu`.
- Local model weights directory (e.g. `Qwen2.5-7B-Instruct` or `Qwen3.5/3.8`).
- Executable cache path (e.g. `/tmp/...`; avoid `noexec` `/dev/shm` for Triton `.so` caches).

## Quick Start

### 1. 0-NPU Offline Self-Check
```bash
# Zero-dependency check (works on macOS/Linux without vLLM or NPU)
python3 test_standalone_0npu.py
python3 va_ascendc_hotswap/test_0npu.py

# Inside a vllm-ascend container (tests real EngineCore + FastAPI ASGI stack)
PYTHONPATH=$PWD:$PWD/va_ascendc_hotswap:$PYTHONPATH \
OPEN_RSI_SPIKE_ENABLE_SCHED_HOOK=1 \
python3 test_control_plane_0npu.py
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

# Note: "mode":0 + "custom_ops":["all"] keeps ACLGraph active while allowing forward_oot hooks to execute.
python3 -m orsi_vllm_entrypoint \
  --model /path/to/model \
  --dtype bfloat16 \
  --worker-extension-cls orsi_vllm_worker.RSIWorkerExtension \
  --compilation-config '{"mode":0,"custom_ops":["all"],"cudagraph_mode":"FULL_DECODE_ONLY","cudagraph_capture_sizes":[1,2,4,8]}' \
  --port 31888
```

### 3. Control Plane Examples (`/orsi/control`)
```bash
AUTH="Authorization: Bearer ${OPEN_RSI_CONTROL_TOKEN}"
URL="http://127.0.0.1:31888/orsi/control"

# Tier-1: Hot-update scheduler limits & revert
curl -sS -X POST "$URL" -H "$AUTH" -H "Content-Type: application/json" \
  -d '{"action":"hot_sched","updates":{"max_num_seqs":8,"max_num_batched_tokens":4096}}'
curl -sS -X POST "$URL" -H "$AUTH" -H "Content-Type: application/json" \
  -d '{"action":"revert_sched"}'

# Tier-2: Check real inference hit counters & revert hot_code
curl -sS -X POST "$URL" -H "$AUTH" -H "Content-Type: application/json" \
  -d '{"action":"get_stats"}'
curl -sS -X POST "$URL" -H "$AUTH" -H "Content-Type: application/json" \
  -d '{"action":"revert"}'
```

### 4. Single-Card Automated Verification (Track 1: Tier-1 + Tier-2)
```bash
python3 verify_3tier_hotswap.py \
  --phase tier12 \
  --model-path /path/to/model \
  --device0 0 \
  --devices-tp2 "" \
  --port 31888 \
  --output-json ./results_tier12.json
```

### 5. Single-Card Automated Verification (Track 3: Native AscendC `.so` in ACLGraph)
```bash
# Override NPU_ARCH if not on Ascend 950DT (default: dav-3510)
export ASCEND_RT_VISIBLE_DEVICES=0
BUILD_DIR=/tmp/va_ascendc_build
rm -rf "$BUILD_DIR"
bash va_ascendc_hotswap/build.sh "$BUILD_DIR"
python3 va_ascendc_hotswap/native.py "$BUILD_DIR"
python3 va_ascendc_hotswap/verify.py "$BUILD_DIR" \
  --model-path /path/to/model \
  --port 31888
```
