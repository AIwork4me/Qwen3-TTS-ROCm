"""Only exercise selection. No model loads, captures, synthesis or GPU benchmark."""

import json
import sys
from pathlib import Path
from unittest.mock import patch

root = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(root / "QTT-GRAPH-1.0"))
from qtt import select

# Independently freeze the previously qualified parameters.
old = {
    "os": "win32",
    "gfx": "gfx1100",
    "torch": "2.12.0+rocm7.14.1",
    "hip": "7.14.60850",
    "transformers": "4.57.3",
    "qwen_tts": "0.1.1",
}


def test_selection():
    real = select.platform_info()
    cases = {
        "windows_1100": old,
        "windows_1151": old | {"gfx": "gfx1151"},
        "linux_1100": old | {"os": "linux"},
        "wsl2_1100": old | {"os": "linux", "gpu": "WSL Radeon"},
        "missing_os": {k: v for k, v in old.items() if k != "os"},
    }
    for key in ("torch", "hip", "transformers", "qwen_tts"):
        cases["mismatch_" + key] = old | {key: "other"}
    cases["actual"] = real
    results = {}
    for name, info in cases.items():
        expected = all(info.get(k) == v for k, v in old.items())
        with (
            patch.object(select, "platform_info", return_value=info),
            patch.object(select, "ensure_runnable_attention"),
            patch.object(select, "GraphRuntime") as runtime,
        ):
            with select.graph_backend(object(), backend="auto") as choice:
                assert choice.backend == ("rocm_graph" if expected else "official")
                assert (choice.runtime is not None) == expected
                results[name] = choice.backend
            if expected:
                runtime.return_value.install.assert_called_once()
                runtime.return_value.remove.assert_called_once()
            else:
                for explicit in ("rocm_graph", "hybrid_graph"):
                    try:
                        with select.graph_backend(object(), backend=explicit):
                            raise AssertionError("unqualified graph installed")
                    except select.UnsupportedPlatform:
                        continue
                runtime.assert_not_called()
    return {
        "actual": real,
        "auto": results,
        "explicit_denied_on_mismatch": True,
        "scope": "Real selection code with mocked installation and attention probe. WSL uses linux sys.platform.",
    }


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("Run without -O")
    print(json.dumps(test_selection(), indent=2))
