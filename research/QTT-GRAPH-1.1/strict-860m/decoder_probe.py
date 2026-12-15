"""After the campaign, query solver workspace sizes for actual decoder lengths.

No model generation or convolution execution. This is an independent shape check,
not an observation of individual calls inside the timed runs.
"""

import argparse
import ctypes
import hashlib
import json
import math
import os
from contextlib import ExitStack
from pathlib import Path

import torch
from qtt_runtime import hard_exit
from qtt_runtime import miopen_860m as m


def query(lib, handle, channels, width, dilation):
    with ExitStack() as stack:

        def tensor(n, c, w):
            t = m.desc(stack, lib.miopenCreateTensorDescriptor, lib.miopenDestroyTensorDescriptor)
            m.call(lib.miopenSet4dTensorDescriptor, t, m.BF16, n, c, 1, w)
            return t

        kernel = tensor(channels, channels, 7)
        x = tensor(1, channels, width + 6 * dilation)
        y = tensor(1, channels, width)
        op = m.desc(stack, lib.miopenCreateConvolutionDescriptor, lib.miopenDestroyConvolutionDescriptor)
        m.call(lib.miopenInitConvolutionDescriptor, op, 0, 0, 0, 1, 1, 1, dilation)
        size = m.Z()
        status = lib.miopenConvolutionForwardGetSolutionWorkspaceSize(
            handle, kernel, x, op, y, m.SOLVER, ctypes.byref(size)
        )
        return {
            "channels": channels,
            "width": width,
            "dilation": dilation,
            "status": status,
            "workspace": size.value,
            "im2col": 2 * channels * 7 * width,
            "eligible": status == 0 and m.unambiguous(channels, width, size.value),
        }


def chunks(total):
    return [min(total - start, 300) + min(25, start) for start in range(0, total, 300)]


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("raw", type=Path)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    plan = json.loads(Path(__file__).with_name("plan.json").read_bytes())
    shapes = set()
    for revision in plan["models"].values():
        cfg = json.loads(
            (Path(os.environ["VDS_MODELS"]) / revision / "speech_tokenizer/config.json").read_bytes()
        )["decoder_config"]
        shapes.add((cfg["decoder_dim"], tuple(cfg["upsampling_ratios"]), tuple(cfg["upsample_rates"])))
    if shapes != {(1536, (2, 2), (8, 5, 4, 3))} or not torch.cuda.get_device_properties(
        0
    ).gcnArchName.startswith("gfx1152"):
        raise RuntimeError("unqualified stack")
    channels, ratios, rates = shapes.pop()
    calls = []
    lengths = set()
    fingerprint = hashlib.sha256(Path(m.__file__).read_bytes()).hexdigest()
    files = list(args.raw.glob("*.json"))
    if len(files) != 46:
        raise ValueError("Require complete worker set")
    for path in sorted(files):
        worker = json.loads(path.read_bytes())
        if not worker["done"] or worker["runtime"]["miopen_860m.py"] != fingerprint:
            raise ValueError(path.name)
        for r in worker["records"]:
            if r["arm"] != "F4" or r["phase"] == "warmup" or r["fallbacks"]:
                continue
            sizes = chunks(r["codes_shape"][0])
            lengths.update(sizes)
            calls.append(([worker["key"], r["phase"], r["scenario"], r["seed"]], sizes, r["immediate_convs"]))
    table = {}
    with ExitStack() as stack:
        lib = m.load_library()
        handle = m.desc(
            stack, lib.miopenCreateWithStream, lib.miopenDestroy, torch.cuda.current_stream(0).cuda_stream
        )
        for length in sorted(lengths):
            width = length * math.prod(ratios)
            ops = []
            for idx, rate in enumerate(rates, 1):
                width *= rate
                for dilation in (3, 9):
                    ops.append(query(lib, handle, channels // (2**idx), width, dilation))
            table[length] = ops
    exceptions = []
    misses = []
    for key, sizes, used in calls:
        predicted = sum(op["eligible"] for size in sizes for op in table[size])
        if used != predicted:
            misses.append(key)
        if used != 8 * len(sizes) or used != predicted:
            exceptions.append({"id": key, "chunks": sizes, "predicted": predicted, "observed": used})
    result = {
        "solver": m.SOLVER,
        "dll_sha256": m.DLL_SHA256,
        "runtime_sha256": fingerprint,
        "nonwarmup_F4_without_graph_fallback": len(calls),
        "count_disagreements": misses,
        "partial_or_disagreeing_calls": exceptions,
        "by_decoded_chunk_length": table,
    }
    args.out.write_text(json.dumps(result, indent=2) + "\n", encoding="utf8")
    print("Compared", len(calls), "calls over", len(table), "lengths, unmatched counts", len(misses))
    hard_exit()


if __name__ == "__main__":
    main()
