"""Stock HW-05 child. Run by absolute path with Python -I and no suite imports."""

import json
import os
from pathlib import Path
import sys
import time


def ascend_paths(raw):
    """Accept only absolute CANN paths, including after resolving symlinks."""
    root = Path("/usr/local/Ascend")
    cwd = Path.cwd().resolve()
    for entry in raw.split(os.pathsep):
        path = Path(entry)
        if root not in path.parents or ".." in path.parts:
            continue
        resolved = path.resolve()
        if root not in resolved.parents or resolved == cwd:
            continue
        if any(
            "vllm-ascend-hotswap" in str(p).lower() or "suite" in p.parts
            for p in (path, resolved)
        ):
            continue
        yield str(resolved)


def clean():
    if any(m.split(".")[0] == "vllm_ascend_hotswap" for m in sys.modules):
        raise RuntimeError("VAHS imported by stock vLLM")
    return True


class StockWorker:
    def stock_detach(self):
        self.profiler = None
        return clean()


def main():
    sys.path.extend(ascend_paths(os.environ.pop("ASCEND_STOCK_PYTHONPATH", "")))
    sys.path.append(str(Path(__file__).parent))  # stock.StockWorker in spawned workers
    from vllm import LLM, SamplingParams

    clean()

    kw, prompts = json.loads(sys.stdin.readline())
    engine = LLM(**kw, worker_extension_cls="stock.StockWorker")

    def tokens(n):
        params = SamplingParams(temperature=0, max_tokens=n, ignore_eos=True, detokenize=False)
        out = engine.generate(prompts[:1], params, use_tqdm=False)[0].outputs[0]
        if len(out.token_ids) != n or out.finish_reason != "length":
            raise RuntimeError("short stock generation")
        return list(out.token_ids)

    def report(**data):
        clean()
        print("STOCK_RESULT " + json.dumps(data), flush=True)
        if sys.stdin.readline() != "continue\n":
            raise RuntimeError("stock collector disconnected")

    ids = tokens(256)
    times = []
    for _ in range(5):
        start = time.perf_counter()
        tokens(1)
        mid = time.perf_counter()
        tokens(65)
        times.append(1000 * (time.perf_counter() - 2 * mid + start) / 64)
    report(pid=os.getpid(), tokens=ids, tpot_ms=times)
    for n in (1, 17):
        engine.start_profile()
        try:
            tokens(n)
        finally:
            engine.stop_profile()
        if engine.collective_rpc("stock_detach") != [True] * kw["tensor_parallel_size"]:
            raise RuntimeError("stock profile cleanup")
        report(n=n)
    if kw.get("quantization") == "ascend":
        params = SamplingParams(
            temperature=0, max_tokens=16, ignore_eos=True, detokenize=False, logprobs=20
        )
        rows = engine.generate(prompts, params, use_tqdm=False)
        report(
            qt=[
                [
                    {
                        str(k): v.logprob
                        for k, v in sorted(row.items(), key=lambda item: item[1].rank)[:20]
                    }
                    for row in output.outputs[0].logprobs
                ]
                for output in rows
            ]
        )


if __name__ == "__main__":
    main()
