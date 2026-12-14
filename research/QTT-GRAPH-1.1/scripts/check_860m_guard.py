"""CPU-only regression checks. Import the pinned runtime and overlay on PYTHONPATH."""

import unittest
from types import SimpleNamespace as NS
from unittest.mock import patch

import torch
from qtt_runtime import gfx1152 as f2


def draw(**kwargs):
    return NS(sequences=torch.randint(2048, (1, 15)))


class FakeGraph:
    def __init__(self, tts, backend):
        self.pred = tts.model.talker.code_predictor
        self.stats = {"fallbacks": [], "replays": 0}
        self.mode = "valid"

    def __enter__(self):
        self.pred.generate = self.replay

    def __exit__(self, *exc):
        self.pred.generate = draw

    def replay(self, **kw):
        if self.mode == "error":
            raise RuntimeError("device error")
        if self.mode != "skipped":
            self.stats["replays"] += 1
        result = draw()
        if self.mode == "rng":
            torch.rand(1)
        elif self.mode == "codes":
            result.sequences[0, 0] ^= 1
        return result


class GuardTests(unittest.TestCase):
    def setUp(self):
        # Substitute the host RNG so the exact rollback contract can run without a GPU.
        self.enterContext(patch.object(f2, "GraphRuntime", FakeGraph))
        fork = torch.random.fork_rng
        self.enterContext(fork(devices=[]))
        self.enterContext(patch.object(torch.random, "fork_rng", lambda devices: fork(devices=[])))
        self.enterContext(patch.object(f2, "_state", lambda: (torch.get_rng_state(), torch.zeros(1))))
        self.enterContext(patch.object(f2, "_restore", lambda state: torch.set_rng_state(state[0])))
        x = NS(ndim=3, shape=(1, 2, 2048), device=torch.device("cuda:0"), dtype=torch.bfloat16)
        self.kw = {
            "inputs_embeds": x,
            "do_sample": True,
            "subtalker_dosample": True,
            "subtalker_top_k": 50,
            "subtalker_top_p": 1.0,
            "subtalker_temperature": 0.9,
        }
        pred = NS(generate=draw)

        def generate(**kwargs):
            torch.rand(2)
            return torch.cat([pred.generate(inputs_embeds=x, **f2.PREDICTOR).sequences for _ in range(3)])

        talker = NS(generate=generate, code_predictor=pred)
        self.tts = NS(model=NS(talker=talker))
        torch.manual_seed(991)
        self.expected = generate()
        self.after = torch.get_rng_state()

    def compare(self, runner, **changes):
        torch.manual_seed(991)
        actual = runner.generate(**(self.kw | changes))
        self.assertTrue(torch.equal(self.expected, actual))
        self.assertTrue(torch.equal(torch.get_rng_state(), self.after))
        self.assertIs(self.tts.model.talker.code_predictor.generate, draw)

    def test_reuse_and_unsupported_request(self):
        runner = f2._Checked(self.tts)
        self.compare(runner)
        self.compare(runner, subtalker_top_k=10)
        self.compare(runner)
        self.assertEqual(runner.stats["frame_checks"], 2)
        self.assertEqual(runner.stats["replays"], 6)
        self.assertEqual(runner.stats["fallbacks"], ["unsupported request"])

    def test_rollback_and_disable(self):
        for mode in ["rng", "codes", "skipped"]:
            with self.subTest(mode=mode):
                runner = f2._Checked(self.tts)
                runner.graph.mode = mode
                self.compare(runner)
                self.assertTrue(runner.disabled)
                self.compare(runner)
                self.assertEqual(runner.stats["frame_checks"], 0)
                self.assertEqual(runner.stats["fallbacks"][-1], "disabled after mismatch")

    def test_device_errors_are_not_hidden(self):
        runner = f2._Checked(self.tts)
        runner.graph.mode = "error"
        with self.assertRaisesRegex(RuntimeError, "device error"):
            runner.generate(**self.kw)
        self.assertIs(runner.talker.code_predictor.generate, draw)

    def test_profile_rejects_unknown_hardware(self):
        self.assertTrue(f2._exclusion(self.tts, None, f2.PLATFORM | {"gfx": "other"}))
        with (
            patch.object(f2.sys, "platform", "win32"),
            patch.object(f2.platform, "release", return_value="11"),
            patch.object(f2, "version", return_value="10.2.0"),
        ):
            self.tts.model.tts_model_type = "base"
            self.assertEqual(f2._exclusion(self.tts, "wrong", f2.PLATFORM), "unqualified snapshot")
            with patch.object(f2, "CORE_SHA", "wrong"):
                self.assertEqual(
                    f2._exclusion(self.tts, "wrong", f2.PLATFORM), "different graph implementation"
                )


if __name__ == "__main__":
    unittest.main()
