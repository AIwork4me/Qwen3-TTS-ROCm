"""CPU contracts for the optional v2 profile. Use the pinned runtime and overlay."""

import unittest
from contextlib import ExitStack, nullcontext
from types import SimpleNamespace as NS
from unittest.mock import Mock, patch

from qtt_runtime import Selection
from qtt_runtime import fused_860m as fused
from qtt_runtime import miopen_860m as mio


class FusedTests(unittest.TestCase):
    def test_short_ambiguous_gemm_and_supported_workspace(self):
        # Measured scratch sizes for 27, 28 and 181 codec frames at 768 channels.
        self.assertFalse(mio.unambiguous(768, 864, 10994688))
        self.assertFalse(mio.unambiguous(768, 896, 11037696))
        self.assertTrue(mio.unambiguous(768, 5792, 26078208))
        self.assertFalse(mio.unambiguous(384, 1, 0))
        self.assertFalse(mio.unambiguous(384, 1, 384 * 7 * 2))

    def test_missing_runtime_uses_stock_decoder(self):
        with ExitStack() as stack, patch.object(mio, "load_library", side_effect=OSError):
            self.assertEqual(mio.prepare(stack, 0), (None, None, "OSError"))
        runtime = NS(stats={})
        with mio.decoder(NS(model=NS(decoder=NS(modules=list))), runtime):
            self.assertEqual(runtime.stats["immediate_convs"], 0)
            self.assertEqual(runtime.stats["decoder_setup"], "unavailable")

    def test_miopen_failure_propagates_and_releases(self):
        def fail():
            return 6

        release = Mock(return_value=0)
        with self.assertRaisesRegex(RuntimeError, "status 6"), ExitStack() as stack:
            mio.desc(stack, lambda p: 0, release)
            mio.call(fail)
        release.assert_called_once()

    def test_compiler_error_keeps_v1(self):
        sel = Selection("full_graph", None, "v1", {})
        with (
            patch.object(fused, "platform_info", return_value={}),
            patch.object(fused, "_exclusion", return_value=""),
            patch.object(fused, "ensure_runnable_attention"),
            patch.object(
                fused.torch.backends.cuda, "fp16_bf16_reduction_math_sdp_allowed", return_value=False
            ),
            patch.object(fused.torch.cuda, "current_device", return_value=0),
            patch.object(fused, "kernel", return_value=None),
            patch.object(fused, "compile_op", side_effect=RuntimeError("compiler")),
            patch.object(fused.checked_860m, "backend", return_value=nullcontext(sel)),
            fused.backend(None, "rev") as backend,
        ):
            self.assertIs(backend, sel)

    def test_official_retry_skips_immediate_path(self):
        obj = object.__new__(fused.Tuned)
        obj.stats = {"frame_checks": 1, "fallbacks": []}

        def valid():
            obj.stats["frame_checks"] += 1

        def retry():
            valid()
            obj.stats["fallbacks"].append("drift")

        with patch.object(fused.CheckedF4, "_generate", side_effect=valid):
            obj._generate()
            self.assertTrue(obj.decode_ready)
        with patch.object(fused.CheckedF4, "_generate", side_effect=retry):
            obj._generate()
            self.assertFalse(obj.decode_ready)
        with patch.object(fused.CheckedF4, "_generate", return_value=None):
            obj._generate()
            self.assertFalse(obj.decode_ready)


if __name__ == "__main__":
    unittest.main()
