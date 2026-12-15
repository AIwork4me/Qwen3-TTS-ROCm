"""CPU-only contracts for the optional F4 overlay on qtt_runtime 1.1.0."""

import unittest
from contextlib import nullcontext
from types import SimpleNamespace as NS
from unittest.mock import Mock, patch

import torch
from qtt_runtime import Selection, UnsupportedGraph
from qtt_runtime import checked_860m as f4
from qtt_runtime.gemv_860m import projections
from qtt_runtime.gfx1152_f4 import Aligned


class Runner:
    def __init__(self):
        self.graph = Mock()
        self.ctrl = torch.tensor([0, 4])
        self.l0 = torch.tensor(4)
        self.codes = torch.tensor([[11, 12]])
        self.hidden = torch.tensor([13])
        self.logits = torch.tensor([14])


class GuardTests(unittest.TestCase):
    def setUp(self):
        self.runner = Runner()
        self.stats = {"frame_checks": 0}
        self.check = f4.ReplayCheck(self.runner, self.stats)
        self.reference = NS(
            hidden_states=(None, self.runner.codes.clone()),
            past_hidden=self.runner.hidden.clone(),
            logits=self.runner.logits.clone(),
        )
        self.check.reference = Mock(return_value=self.reference)
        self.enterContext(patch.object(torch.random, "fork_rng", return_value=nullcontext()))
        self.state = self.enterContext(
            patch.object(f4, "_state", return_value=(torch.tensor(1), torch.tensor(2)))
        )

    def test_once_per_bind(self):
        for _ in range(3):
            self.check.replay()
        self.assertEqual(self.stats["frame_checks"], 1)
        self.assertEqual(self.runner.graph.replay.call_count, 3)
        self.check.armed = True
        self.check.replay()
        self.assertEqual(self.stats["frame_checks"], 2)

    def test_output_or_rng_alone_trips_guard(self):
        for name in ("codes", "hidden", "logits"):
            with self.subTest(name=name), self.assertRaises(UnsupportedGraph):
                data = getattr(self.runner, name)
                data.add_(1)
                try:
                    self.check.replay()
                finally:
                    data.sub_(1)
        for idx in (0, 1):
            a = self.state.return_value
            b = list(a)
            b[idx] = a[idx] + 1
            self.state.side_effect = [a, b]
            with self.subTest(rng=idx), self.assertRaises(UnsupportedGraph):
                self.check.replay()
        self.assertEqual(self.stats["frame_checks"], 0)

    def test_device_error_propagates(self):
        self.runner.graph.replay.side_effect = RuntimeError("device failure")
        with self.assertRaisesRegex(RuntimeError, "device failure"):
            self.check.replay()

    def test_buckets_and_limit(self):
        for cap, start in ((127, 1), (255, 128), (512, 256), (1024, 513)):
            for n in (cap, start):
                self.assertEqual(Aligned._capacity(None, n - 1, 900, 0), cap)
        with self.assertRaises(UnsupportedGraph):
            Aligned._capacity(None, 700, 900, 324)

    def test_scoped_projections_restore_even_on_error(self):
        layer = torch.nn.Linear(1024, 1024, bias=False, device="meta")
        orig = layer.forward
        with self.assertRaisesRegex(RuntimeError, "stop"), projections(layer):
            self.assertNotEqual(orig, layer.forward)
            self.assertEqual(layer(torch.empty(2, 1024, device="meta")).shape, (2, 1024))
            raise RuntimeError("stop")
        self.assertEqual(orig, layer.forward)

    def test_compiler_fallback_and_platform_exclusion(self):
        sel = Selection("pred_graph", None, "", {})
        with (
            patch.object(f4, "platform_info", return_value={}),
            patch.object(f4, "_exclusion", return_value="unqualified snapshot") as gate,
            patch.object(f4, "ensure_runnable_attention"),
            patch.object(torch.backends.cuda, "fp16_bf16_reduction_math_sdp_allowed", return_value=False),
            patch.object(torch.cuda, "current_device", return_value=0),
            patch.object(f4, "kernel", side_effect=OSError("HIPRTC")) as compiler,
            patch.object(f4, "predictor_backend", return_value=nullcontext(sel)),
        ):
            with f4.backend(None, "wrong") as excluded:
                self.assertEqual(excluded.backend, "official")
            compiler.assert_not_called()
            gate.return_value = ""
            with f4.backend(None, "ok") as fallback:
                self.assertEqual(fallback.backend, "pred_graph")
                self.assertIn("OSError", fallback.reason)


if __name__ == "__main__":
    unittest.main()
