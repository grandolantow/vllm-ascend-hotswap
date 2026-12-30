"""Exercise both real transport decoders at the JSON collective boundary."""

import json
import subprocess
import sys
import unittest
from types import SimpleNamespace
from typing import get_args
from unittest.mock import AsyncMock, Mock

from vllm_ascend_hotswap import core
from vllm_ascend_hotswap.adapters import vllm_ascend as serial
from vllm_ascend_hotswap.adapters.control import AsyncVllmAscendHotSwapAdapter
from vllm_ascend_hotswap.core import protocol, types as dto


def witness():
    return dto.RankWitness(
        0,
        0,
        "Base",
        None,
        dto.PhysicalIncarnation(
            0, 0, 0, 0, 0, 0, "node", "ns", 42, "start", "worker", "device", "ptr", 1
        ),
        dto.LogicalState("Base", "manifest", "model", "cfg", "bf16", 1, 1, 1, False, 2, "weights"),
        {},
        {},
        {},
        False,
        {"symbol": 2},
        3,
        0,
        0,
        1,
        {"Base": "active"},
        {"1": 42},
        compiler_witness=dto.CompilerWitness("3", "3", True, 1, None, "fx", marker_slots=(0, 1)),
        decode_shapes=((1, 1), (6, 2)),
        step_ms=(1.5,),
    )


class Transport(unittest.IsolatedAsyncioTestCase):
    def setUp(self):
        self.env = dto.TxEnvelope(1, "tx", 0, 1, "participants", "target", 1)
        self.llm = Mock()
        self.serial = serial.VllmAscendHotSwapAdapter(self.llm, [0], generate=None)
        self.collective = AsyncMock()
        self.http = AsyncVllmAscendHotSwapAdapter(
            SimpleNamespace(engine_core=SimpleNamespace(call_utility_all_async=self.collective)), None
        )

    def deliver(self, payload):
        self.llm.collective_rpc.return_value = [payload]
        self.collective.return_value = [[payload]]

    async def test_every_stage(self):
        expected = witness()
        self.deliver(json.loads(json.dumps(dto.to_wire(expected))))
        for op in get_args(protocol.WitnessStage):
            with self.subTest(op=op):
                self.assertEqual(await self.http.rpc(op, self.env), [expected])
                self.assertEqual(self.serial.rpc(self.env, op), [expected])
                self.assertIsInstance(self.serial.last[op][0], dto.RankWitness)

    async def test_wrong_target_never_dispatched(self):
        for op in ("activate", "commit", "clean"):
            for link in (self.serial, self.http):
                with self.subTest(op=op, adapter=type(link).__name__), self.assertRaises(dto.FencedError):
                    await link.transition(self.env, op, "Base", "wrong")
        self.llm.collective_rpc.assert_not_called()
        self.collective.assert_not_awaited()

    async def test_malformed_witness_fenced(self):
        row = dto.to_wire(witness())
        for invalid in (
            None,
            {},
            dict(row, incarnation=None),
            dict(row, rank=True),
            dict(row, decode_shapes="11"),
            dict(row, foreign_tag="bad"),
        ):
            self.deliver(invalid)
            for op in ("active", "trial_check"):
                with self.subTest(op=op, payload=invalid):
                    with self.assertRaises(dto.RecoveryRequired):
                        self.serial.rpc(self.env, op)
                    with self.assertRaises(dto.RecoveryRequired):
                        await self.http.rpc(op, self.env)

    async def test_receipt_with_nested_witness(self):
        w = witness()
        row = dto.RankReceipt(
            0,
            0,
            "activate",
            "tx",
            1,
            "Base",
            None,
            None,
            w.incarnation,
            w.logical_state,
            post_apply_witness=w,
        )
        self.deliver(dto.to_wire(row))
        self.assertEqual(self.serial.rpc(self.env, "activate"), [row])
        self.assertEqual(await self.http.rpc("activate", self.env), [row])

    def test_trial_check_retains_pause(self):
        self.deliver(dto.to_wire(witness()))
        for op in protocol.TRIAL_OPS:
            self.serial.paused = True
            self.serial.rpc(self.env, op)
            self.assertEqual(self.serial.paused, op == "trial_check")

    def test_plan_and_intent(self):
        intent = dto.PatchIntent(
            "Base",
            slots={"attention@1": "def build(deps): return None"},
            expected_ranks=frozenset({0}),
            target_buckets=(1,),
            state_compatibility=dto.StateCompatibility.IDENTICAL,
        )
        caps = dto.AdapterCapabilities(
            "test", "FULL_DECODE_ONLY", "3", False, (1, 2), True, supports_compiler_invalidation=True
        )
        plan = core.plan_patch(intent, caps)
        self.assertEqual(dto.parse_intent(dto.to_wire(intent)), intent)
        self.assertEqual(serial._unpack_plan(dto.to_wire(plan)), plan)
        self.assertEqual(dto.digest(plan), dto.digest(dto.to_wire(plan)))

    def test_tables(self):
        self.assertEqual(protocol.WITNESS_STAGES, {"arm", "post_apply", "active", "restored", "restart"})
        self.assertEqual(protocol.TRIAL_OPS, {"trial_open", "trial_start", "trial_stop", "trial_check"})
        self.assertEqual(protocol.WITNESS_OPS, set(get_args(protocol.WitnessStage)))
        self.assertEqual(protocol.TARGETED_TRANSITIONS, {"activate", "commit", "clean"})

    def test_exports_and_round_trip(self):
        from vllm_ascend_hotswap.core import wire

        for name in (
            "to_wire",
            "from_wire",
            "_unpack_row",
            "_unpack_plan",
            "canonical",
            "digest",
            "parse_intent",
            "strict_rpc_ok",
        ):
            self.assertIs(getattr(core, name), getattr(wire, name))
            self.assertIs(getattr(dto, name), getattr(wire, name))
        for name in ("from_wire", "_unpack_row", "_unpack_plan"):
            self.assertIs(getattr(serial, name), getattr(wire, name))
        receipt = dto.TxReceipt(
            "tx",
            dto.Verdict.REJECTED,
            "Base",
            0,
            dto.HotSwapTier.REJECT,
            dto.PhaseTimings(wall_ms=5, witness_ms=2),
            None,
        )
        payload = wire.to_wire(receipt)
        self.assertEqual(wire.from_wire(payload, dto.TxReceipt), receipt)
        with self.assertRaises(ValueError):
            wire.from_wire(dict(payload, is_verified=True), dto.TxReceipt)

    def test_import_without_torch(self):
        subprocess.run(
            [
                sys.executable,
                "-S",
                "-c",
                """
import sys
import vllm_ascend_hotswap
import vllm_ascend_hotswap.core.wire
assert not any(m.split('.')[0] in ('torch','torch_npu','vllm') for m in sys.modules)
""",
            ],
            check=True,
        )

    def test_int_enum_rejects_boolean(self):
        for flag in (True, False):
            with self.assertRaises(TypeError):
                dto.from_wire(flag, dto.HotSwapTier)
        self.assertIs(dto.from_wire(1, dto.HotSwapTier), dto.HotSwapTier.L1_HOT_FAST)

    def test_single_fixed_tuple(self):
        self.assertEqual(dto.from_wire([1], tuple[int]), (1,))
        for data in ([], [1, 2]):
            with self.assertRaises(ValueError):
                dto.from_wire(data, tuple[int])
        self.assertEqual(dto.from_wire([1, 2], tuple[int, ...]), (1, 2))
