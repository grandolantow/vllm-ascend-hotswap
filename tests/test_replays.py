import unittest

from vllm_ascend_hotswap.core.cold_verify import evaluate_replays


def reports():
    return [
        [
            dict(
                model="m",
                device="npu",
                rep=i,
                order=(i + j) % 2,
                accuracy=1,
                passed=True,
                results=[
                    dict(
                        case="decode",
                        length=6144,
                        batch_size=1,
                        accuracy=1,
                        passed=True,
                        tpot_ms=1 - 0.1 * j,
                        p95_ms=2,
                        prefix_hit_rate=0.98,
                        tokens=32,
                        checked_tokens=36,
                        input_digest="x",
                        output_digest="y",
                        timing_scope="decode",
                    )
                ],
            )
            for j in range(2)
        ]
        for i in range(4)
    ]


class Replays(unittest.TestCase):
    def test_screen(self):
        result = evaluate_replays(reports(), {"min_prefix_hit": 0.95})
        self.assertTrue(result["screen_passed"])
        self.assertNotIn("accepted", result)
        self.assertFalse(evaluate_replays(reports(), {"min_prefix_hit": 1})["screen_passed"])

    def test_invalid_evidence(self):
        for key, value in [
            ("order", 0),
            ("rep", 1),
            ("checked_tokens", 31),
            ("input_digest", "different"),
            ("timing_scope", ""),
        ]:
            trial = reports()
            report = trial[0][1]
            (report if key in report else report["results"][0])[key] = value
            with self.assertRaises(ValueError):
                evaluate_replays(trial, {})


class SteadyState(unittest.TestCase):
    def setUp(self):
        self.base = dict(
            workload_digest="fixed",
            token_ids=list(range(256)),
            tpot_ms=10.0,
            kernels=123,
            trace_digest="trace",
            qt01_kl=0.0,
            qt01_mismatches=0,
        )
        self.repeat = dict(self.base, tpot_ms=10.2)
        self.phases = {
            s: dict(self.base, tpot_ms=10.15) for s in ("unattached", "committed", "rolled_back")
        }

    def check(self):
        from vllm_ascend_hotswap.core.cold_verify import check_zero_tax

        return check_zero_tax(self.base, self.repeat, self.phases, w8a8=True)

    def test_aa_noise_and_hard_vetoes(self):
        self.assertTrue(self.check()["accepted"])
        for field, bad in [
            ("kernels", 124),
            ("qt01_kl", 1e-8),
            ("qt01_mismatches", 1),
            ("tpot_ms", 10.3),
            ("token_ids", [0] * 256),
        ]:
            with self.subTest(field=field):
                self.phases["committed"] = dict(self.base, **{field: bad})
                self.assertEqual(self.check()["failed_phases"], ["committed"])

    def test_missing_phase_or_trace_is_not_evidence(self):
        with self.assertRaises(ValueError):
            self.phases["rolled_back"]["trace_digest"] = ""
            self.check()
        del self.phases["rolled_back"]
        with self.assertRaises(ValueError):
            self.check()
