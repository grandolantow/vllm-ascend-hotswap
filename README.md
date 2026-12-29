# vLLM-Ascend Hot-Swap v2

Python 3.11+ 适用。核心事务、引用扫描、图生命周期和验收计算只依赖标准库。运行时适配器由所在的 vLLM-Ascend 环境提供引擎依赖。以下命令从仓库根目录执行。

## 0-NPU 验收

在已有 FastAPI 和 Ruff 的环境直接执行下列命令。新环境可先运行 `python3 -m pip install -e '.[test]'`。未安装 vLLM 时，控制面测试使用临时引擎模块和真实 FastAPI 应用。

```bash
python3 -m unittest discover -s tests -v
python3 test_standalone_0npu.py && python3 test_control_plane_0npu.py
python3 va_ascendc_hotswap/test_0npu.py
ruff check .
```

更多无上下文一键可运行 Demo（涵盖 0-NPU 三态 2PC 零税演练与 950DT 真机 L1/L2/L3/AscendC `.so` 演练）见 [`examples/v2_demos/README.md`](examples/v2_demos/README.md)。

`tests/test_v2.py` 中的 `Transactions` 用模拟设备执行真实控制器和 worker，覆盖默认捕图、无标记重捕、预热、撤销、DP 故障和 HTTP 控制路径。它无法证明设备性能或实际融合。用 `core.cold_verify.check_zero_tax` 分别核验每种工作负载的原生 A/A、未挂载、提交后和回滚后数据。三阶段都需要相同工作负载、256 个贪心 token、kernel 计数和 trace 摘要。W8A8 还需要 QT01 的 KL 和 mismatch 数据。

## 在已获授权的设备上接入

1. 仅使用当前租约中的卡。将 `ASCEND_RT_VISIBLE_DEVICES` 设为明确的物理卡列表。可另设 `VAHS_ALLOWED_DEVICES` 限制范围。单机需要 DP × TP 张卡和 `FULL_DECODE_ONLY` 图。
2. 从源码运行时设置 `PYTHONPATH="$PWD:$PYTHONPATH"` 和 `OPEN_RSI_SPIKE_ENABLE_SCHED_HOOK=1`，让 EngineCore 在子进程中安装排空、缓存和内存回收 RPC。包不会全局安装 `sitecustomize.py`，未显式启用时该文件不操作引擎。
3. 设置 `OPEN_RSI_CONTROL_TOKEN`、`OPEN_RSI_ENGINE_GENERATION` 和私有可写目录 `OPEN_RSI_V12_CMD_DIR`。每个独立服务用单独目录。故障恢复时保留原目录中的 `vahs.sqlite`。使用单个 HTTP 前端，启动 `python3 -m orsi_vllm_entrypoint --host 127.0.0.1 --worker-extension-cls orsi_vllm_worker.RSIWorkerExtension` 并追加该模型的参数。仅向可信操作员开放，控制面可以执行 Python 和原生代码。
4. 向 `/orsi/control` POST JSON，使用 `Authorization: Bearer <token>`。先用 `tx_inspect` 查看各 rank，再用 `tx_plan` 检查 `intent`。执行 `tx_apply` 时提供 `intent`、`probes` 和 `restore_probes`。后两者分别对应目标版本和事务开始时的版本。`tx_rollback` 也要求这两组探针。每个探针包含 `id`、`prompts`、`max_tokens` 和 `expected_digest`。用独立冷启动的逐请求 token ID 二维数组调用 `vllm_ascend_hotswap.core.types.digest` 生成预期摘要，探针须覆盖受影响的所有桶，每桶至少两次 replay。
5. 发生不确定投递时查 `tx_status`。保留围栏，重新创建符合账本已决版本的整组 worker，再用 `tx_confirm_restart` 和独立探针核验新进程身份与版本。不能通过清空账本来恢复旧服务。

默认 Plan A 直接服务已验收的图。Python 标量标记可能增加一次 kernel 下发。若要求图内无标记，在 `intent` 中设 `recapture_clean_graph=true`。Plan B 在同一暂停窗口先销毁验证图再重捕，要求单个现存图池、新目标和两次输出一致。它提供间接的执行证据。对不受支持的绑定、布局或编译证据，事务会拒绝或要求冷重启。L3 整体睡眠要求已回到 Base、level 1 和 ND 权重。L4 的代际切换需要接入实际的 TurboCaMem 后端。

## AscendC 单卡示例

在已获得单卡租约、已加载 CANN 环境、设好 `PYTHONPATH` 及 `ASCEND_RT_VISIBLE_DEVICES` 后执行。若本地版本文件不可用，将 `VAHS_CANN_VERSION` 设为实际的 CANN 主次版本。使用私有的、允许加载动态库的构建目录。

```bash
bash va_ascendc_hotswap/build.sh "$BUILD_DIR"
python3 va_ascendc_hotswap/native.py "$BUILD_DIR"
# 先将独立冷启动探针写入 $BUILD_DIR/cold_probes.json
python3 va_ascendc_hotswap/verify.py "$BUILD_DIR" --model-path "$MODEL_PATH"
```

探针文件是以 `Base`、`v1_exact`、`v2_causal_scale`、`v3_retiled_exact` 为键的 JSON 对象。每个值是一组上述探针，覆盖示例的 1、2、4、8 桶。构建会生成 `manifest.json` 和每个哈希目录下的只读共享库。示例从 `micro.json` 读取微测结果并输出 `track_a.json`。动态宽度需要满足相应 TILE 的整除约束。

<details>
<summary>v1 历史实验和旧脚本（其中的真机数字与命令仅适用于当时版本）</summary>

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

</details>
