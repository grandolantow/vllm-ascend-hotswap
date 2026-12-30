"""Wave 2 controller example. Run as python3 -m examples.v2_demos.wave2.

Offline suite and fault codes
    python3 -m unittest discover -s tests -p 'test_wave2*.py' -v

950DT only, inside the scheduled container with CANN set_env.sh sourced, an
installed wheel and VAHS_ALLOWED_DEVICES set to the assigned cards. Record
the image digest separately. Keep the original Ascend plugin allowlist.
    python3 -m examples.v2_demos.wave2 detect
    python3 -m examples.v2_demos.wave2 build --root ./artifacts
    python3 -m examples.v2_demos.wave2 serve --root ./run -- MODEL --tensor-parallel-size 2
    python3 -m examples.v2_demos.wave2 prepare --input next.json
    python3 -m examples.v2_demos.wave2 status
    python3 -m examples.v2_demos.wave2 stage --input next.json
    python3 -m examples.v2_demos.wave2 observe-start --tx ID
    python3 -m examples.v2_demos.wave2 observe-stop --tx ID
    python3 -m examples.v2_demos.wave2 abort --tx ID
    python3 -m examples.v2_demos.wave2 commit --tx ID --evidence REF

Supply VAHS_CONTROL_TOKEN, VAHS_ENGINE_GENERATION and VAHS_WORLD_SIZE to both
processes. Use either abort or commit. Keep each command directory stable
through restart. Input is a JSON object with intent, probes, restore_probes
and optional ttl_s. Use the real frozen golden digests. Run Golden and untimed
warmup before observing FastProbe. Stop observation before official timing.
Only commit after all gates and the isolated source commit. Calibrate Base FX
with a distinct synchronous prewarm before the first verified AOT hit.

Mode 3 needs VAHS_CANN_VERSION and VAHS_SHADOW_FACTORY=module:function in
the deployment environment. The trusted factory takes (spec, fake_mode) and
returns the unpatched bound forward, args, kwargs and VllmBackend. Reconstruct
the single wrapper from structure and fake strided parameters. The child
applies module patches and the requested marker policy. Never read
checkpoints, initialize an engine, join HCCL or create KV. An unavailable
factory/unsupported wrapper must fail closed. Only set VAHS_SHADOW_DEVICE
to an authorized card when measuring the optional CANN fallback. Verify peak
and residual HBM independently. The status command exposes job keys, never
an importable artifact path. SHADOW_COMPILE_UNAVAILABLE requires explicit
cancel before synchronous retry. AOT_TIER2_STALE_RELOAD rejects a bundle.
On RECOVERY_REQUIRED stop inference, replace every worker, then confirm
with independent restart probes. Never reverse a lost commit ACK.
"""

import argparse
import asyncio
import json
import os
from pathlib import Path
import sys
from vllm_ascend_hotswap.adapters.native_build import build_next
from vllm_ascend_hotswap.client import HotSwapClient, http_transport
from vllm_ascend_hotswap.core.types import parse_intent, to_wire
from vllm_ascend_hotswap.plugins.endpoint import detect_mode, probe


def main():
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument(
        "action",
        choices=[
            "detect",
            "build",
            "serve",
            "inspect",
            "prepare",
            "status",
            "cancel",
            "stage",
            "observe-start",
            "observe-stop",
            "commit",
            "abort",
            "confirm",
            "manifest",
        ],
    )
    parser.add_argument("--url", default="http://127.0.0.1:8000")
    parser.add_argument("--input", type=Path)
    parser.add_argument("--root", type=Path)
    parser.add_argument("--tx")
    parser.add_argument("--evidence")
    args, flags = parser.parse_known_args()
    op = args.action
    if op == "detect":
        return dict(plugin_mode=detect_mode(), capabilities=probe(), python=sys.version)
    if op == "build":
        return asyncio.run(build_next("va_ascendc_hotswap/build.sh", args.root))
    if op == "manifest":
        # Display only. A client-provided manifest never grants loading authority.
        return json.loads(args.input.read_text())
    token = os.environ["VAHS_CONTROL_TOKEN"]
    client = HotSwapClient(
        http_transport(args.url, token),
        ranks=range(int(os.environ["VAHS_WORLD_SIZE"])),
        generation=os.environ["VAHS_ENGINE_GENERATION"],
        mode=None if op == "serve" else "compat",
    )
    if op == "serve":
        env = client.launch_env(os.environ, args.root, token)
        command = client.launch_command(sys.executable, flags[1:] if flags[:1] == ["--"] else flags)
        os.execve(sys.executable, command, env)
    data = json.loads(args.input.read_text()) if args.input else {}
    if op == "prepare":
        return client.prepare_next(parse_intent(data["intent"]))
    if op == "stage":
        return client.stage_trial(parse_intent(data.pop("intent")), **data)
    if op == "status":
        result = client.status(args.tx)
        if not result["recovery_required"]:
            result["jobs"] = client.prepare_status()
        return result
    if op == "confirm":
        return client.confirm_restart(probes=data["probes"])
    if op == "cancel":
        return client.cancel_prepare()
    if op == "inspect":
        return client.inspect()
    if not args.tx:
        parser.error("--tx required")
    if op == "observe-start":
        return client.observe_start(args.tx)
    if op == "observe-stop":
        return client.observe_stop(args.tx)
    if op == "abort":
        return client.abort_trial(args.tx)
    if not args.evidence:
        parser.error("--evidence required")
    return client.commit_trial(args.tx, evidence_ref=args.evidence)


if __name__ == "__main__":
    print(json.dumps(to_wire(main()), indent=2))
