# v2 verification and dual-ring runs

Run from the root of `vllm-ascend-hotswap`. These previews use no NPU or Docker daemon.

```sh
python3 examples/v2_demos/demo_01_zero_tax_2pc_cpu.py --json
python3 examples/v2_demos/demo_02_vllm_ascend_950dt.py --dry-run --json
python3 tools/v2_950dt_verify/run_stage_a.py --track t6_tp2_27b_rss15 --cards 6,7 --out /tmp/vahs-preview --dry-run
python3 tools/dual4_ds41_rsi/ring_manager.py start --dry-run
```

Demo 01 runs the transaction controller with simulated graph replays and a synthetic ELF64 file.
Demo 02 defaults to preview. Its `--live` mode runs T1 followed by T3. Use separate
output directories for previews and measurements. The Stage A CLI atomically replaces
`v2_<track>_results.json` in the selected directory, including for a preview.

## Live prerequisites

Use an existing exclusive whole-host lease. Set `RSI_JOB` to the active job name for
`s00886374` in `npu-lock status`. The launcher neither reserves nor extends time.
Check the dry-run mounts, card mapping, local offline weights, Docker image and host ports.
Stage A expects the frozen `hotswap-bench` checkout next to this repository. Run T1–T6
on their disjoint defaults, then T7 after T1 frees card 0. Stop all Stage A work before Stage B.
Omit `--dry-run` on the Stage A CLI for a measured run. A successful launch alone cannot
produce a PASS. Inspect its arm receipts, container log and scoped device readings.

T2 injects the stale AOT flag on a live compiler target and restores it on exit.
The RMSNorm and TP2 X01 cold references each use a separate process and separate caches.
T4 tests layout compatibility with real format casts and a recording staging backend.
T6 identifies EngineCore from the common parent of the two spawned workers and requires
an acknowledgement from its memory reclaim RPC.

## Dual rings

Set `HOST_IP` and `NET_IF` if the recipe defaults differ on the leased machine.
Use a fresh output directory per start. The same directory identifies the two containers,
their independent control tokens, caches and transaction ledgers. Keep its contents private.

```sh
manager=tools/dual4_ds41_rsi/ring_manager.py
out=/data/hotswap_bench_live/stage_b_v2_run01
python3 "$manager" start --out "$out"
python3 "$manager" health --out "$out"
python3 "$manager" benchmark --out "$out"
python3 "$manager" apply_patch --ring ring0 --out "$out" --patch candidate.json
python3 "$manager" benchmark --ring ring0 --out "$out"
python3 "$manager" rollback --ring ring0 --out "$out"
python3 "$manager" stop --out "$out"
```

The default target is both rings. Start and stop own both. Mutations are independent per ring.
Each input JSON object contains a serialized `PatchIntent` under `intent`, plus nonempty
`probes` and `restore_probes`. Each probe requires `id`, `prompts`, `max_tokens` and
`expected_digest`. Compute each digest with `vllm_ascend_hotswap.core.types.digest`
over ordered lists of token IDs from an independent reference. Use candidate outputs for
`probes` and incumbent outputs for `restore_probes`. Include enough simultaneous prompts to
exercise all four DP ranks. Rollback reverses the saved probe sets. Supply only trusted
patches as candidate code executes inside the serving process.

Benchmark latency uses client-side stream arrival times. If a chunk contains several tokens,
its interval is divided evenly across them. Raw chunk sizes are saved with each run.
The watchdog writes `monitor_state.json` and reads each slot's `hotswap_events.jsonl`.
Use `python3 tools/dual4_ds41_rsi/event_monitor.py --once --out "$out"` for a snapshot.
On a breaker trip, inspect `STOP_AND_TRIAGE.json`, `TRIAGE_SUMMARY.md` and `after.json`.
The supervisor exits with code 42. A missing post-run idle check leaves teardown unverified.
