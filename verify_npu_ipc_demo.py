"""Minimal Cross-Process Ascend NPU HBM Zero-Copy IPC Weight Cache Prototype (Tier-3B).

Verifies whether a resident daemon process on Ascend 950DT (torch_npu 2.13 + CANN 9.3) can hold
weights in NPU HBM and export zero-copy IPC handles (`torch.multiprocessing.reductions` /
`_share_npu_`) to a freshly spawned worker process with 0 disk I/O and 0 H2D copy.
"""

import argparse
import json
import multiprocessing as mp
import pathlib
import time
from typing import Any, Dict


def _daemon_proc(conn, num_mb: int, device_id: int) -> None:
    import torch
    import torch_npu  # noqa: F401
    from torch.multiprocessing import reductions as mp_red

    torch.npu.set_device(device_id)
    n_elems = (num_mb * 1024 * 1024) // 2  # bfloat16 = 2 bytes
    t0 = time.monotonic()
    # Deterministic weight pattern in NPU HBM
    w = torch.arange(n_elems, dtype=torch.float32, device="cpu").remainder_(97.0).to(torch.bfloat16)
    t_h2d0 = time.monotonic()
    w_npu = w.to(f"npu:{device_id}")
    torch.npu.synchronize()
    h2d_ms = round((time.monotonic() - t_h2d0) * 1000.0, 2)
    expected_sum = float(w_npu[:4096].float().sum().item())
    expected_tail = float(w_npu[-4096:].float().sum().item())
    data_ptr = int(w_npu.data_ptr())

    t_exp0 = time.monotonic()
    try:
        fn, args = mp_red.reduce_tensor(w_npu)
        export_ms = round((time.monotonic() - t_exp0) * 1000.0, 2)
        conn.send(
            {
                "ok": True,
                "reduce_fn_name": fn.__name__,
                "reduce_fn": fn,
                "reduce_args": args,
                "expected_sum": expected_sum,
                "expected_tail": expected_tail,
                "daemon_data_ptr": data_ptr,
                "h2d_ms": h2d_ms,
                "export_ms": export_ms,
                "total_daemon_prep_ms": round((time.monotonic() - t0) * 1000.0, 2),
            }
        )
    except Exception as exc:
        conn.send({"ok": False, "stage": "export", "error": f"{type(exc).__name__}: {exc}"})
        return

    # Keep tensor alive until client finishes reading & verifying
    _ = conn.recv()
    del w_npu
    torch.npu.synchronize()


def _client_proc(conn, device_id: int, out_q) -> None:
    import torch
    import torch_npu  # noqa: F401

    torch.npu.set_device(device_id)
    msg = conn.recv()
    if not msg.get("ok"):
        out_q.put(msg)
        return
    try:
        t0 = time.monotonic()
        rebuilt = msg["reduce_fn"](*msg["reduce_args"])
        torch.npu.synchronize()
        attach_ms = round((time.monotonic() - t0) * 1000.0, 3)

        got_sum = float(rebuilt[:4096].float().sum().item())
        got_tail = float(rebuilt[-4096:].float().sum().item())
        exact = (got_sum == msg["expected_sum"]) and (got_tail == msg["expected_tail"])
        out_q.put(
            {
                "ok": exact,
                "reduce_fn_name": msg["reduce_fn_name"],
                "daemon_h2d_ms": msg["h2d_ms"],
                "daemon_export_ms": msg["export_ms"],
                "client_ipc_attach_ms": attach_ms,
                "client_shape": list(rebuilt.shape),
                "client_dtype": str(rebuilt.dtype),
                "client_device": str(rebuilt.device),
                "expected_sum": msg["expected_sum"],
                "got_sum": got_sum,
                "expected_tail": msg["expected_tail"],
                "got_tail": got_tail,
                "exact_match": exact,
            }
        )
        del rebuilt
        torch.npu.synchronize()
    except Exception as exc:
        out_q.put({"ok": False, "stage": "client_attach", "error": f"{type(exc).__name__}: {exc}"})
    finally:
        conn.send("done")


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--size-mb", type=int, default=1024, help="Resident HBM weight buffer size in MB (default 1024 MB = 1 GB)")
    p.add_argument("--device-id", type=int, default=0)
    p.add_argument("--output-json", default="./results_npu_ipc.json")
    args = p.parse_args()

    ctx = mp.get_context("spawn")
    parent_conn, child_conn = ctx.Pipe()
    out_q = ctx.Queue()

    p_daemon = ctx.Process(target=_daemon_proc, args=(parent_conn, args.size_mb, args.device_id))
    p_client = ctx.Process(target=_client_proc, args=(child_conn, args.device_id, out_q))
    p_daemon.start()
    p_client.start()

    res: Dict[str, Any] = out_q.get(timeout=120)
    p_client.join(timeout=30)
    p_daemon.join(timeout=30)
    res["size_mb"] = args.size_mb
    res["device_id"] = args.device_id
    pathlib.Path(args.output_json).write_text(json.dumps(res, indent=2), encoding="utf-8")
    print(json.dumps(res, indent=2), flush=True)


if __name__ == "__main__":
    main()
