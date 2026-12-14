"""Isolate the 860M SDPA reduction drift on live and synthetic decode calls."""

import argparse
import json
import os
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import measure_860m_prefix as fixture
import probe_studio as probe
import qtt_runtime as qtt
import torch
import torch.nn.functional as F
from qtt_runtime.gfx1152_f4 import AlignedStep
from qwen_tts import Qwen3TTSModel
from transformers.integrations.sdpa_attention import repeat_kv


def compare(q, k, v, expected, cap, grouped_op=AlignedStep.aligned):
    n = k.shape[2]

    def math(key, value, mask):
        z = 128**-0.25
        scores = (q.float() * z) @ (repeat_kv(key, 2).float().transpose(-1, -2) * z)
        weights = (scores + mask).softmax(-1)
        return scores[..., :n], weights[..., :n], weights @ repeat_kv(value, 2).float()

    a, b, c = math(k, v, 0)
    kp = torch.arange(cap, device=q.device)
    mask = torch.zeros((1, 1, 1, cap), device=q.device, dtype=q.dtype)
    mask[..., n:] = torch.finfo(q.dtype).min
    key = F.pad(k, (0, 0, 0, cap - n))
    val = F.pad(v, (0, 0, 0, cap - n))
    x, y, z = math(key, val, mask.float())
    naive = F.scaled_dot_product_attention(q, repeat_kv(key, 2), repeat_kv(val, 2), attn_mask=mask)
    if cap == 127:
        fixed = grouped = naive
    else:
        r = SimpleNamespace(kp=kp, cap=cap, ctrl=kp[:2] * 0 + n - 1, grouped=False)
        AlignedStep.layout(r)
        fixed = AlignedStep.aligned(r, None, q, key, val, attention_mask=mask, scaling=128**-0.5)[
            0
        ].transpose(1, 2)
        r.grouped = True
        grouped = grouped_op(r, None, q, key, val, attention_mask=mask, scaling=128**-0.5)[0].transpose(1, 2)
    return torch.stack(
        [
            (u != w).sum()
            for u, w in [
                (expected, c.bfloat16()),
                (a, x),
                (b, y),
                (c, z),
                (naive, expected),
                (fixed, expected),
                (grouped, expected),
            ]
        ]
    )


@torch.inference_mode()
def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--v2", action="store_true", help="test fused key scaling and value packing")
    args = parser.parse_args()
    qtt.ensure_runnable_attention()
    if qtt.platform_info()["gfx"] != "gfx1152":
        raise RuntimeError("Expected gfx1152")
    keys = ["reconstruction", "scores", "softmax", "value_product_f32", "padded_bf16", "aligned_bf16"]
    grouped_op = AlignedStep.aligned
    if args.v2:
        from qtt_runtime.fused_860m import aligned as grouped_op

    keys.append("fused_bf16" if args.v2 else "grouped_bf16")
    report = {"synthetic": []}
    torch.manual_seed(121)
    q = torch.randn((1, 16, 1, 128), device="cuda", dtype=torch.bfloat16)
    k = torch.randn((1, 8, 2055, 128), device="cuda", dtype=torch.bfloat16)
    v = torch.randn_like(k)
    for lo, cap in ((1, 127), (128, 255), (256, 512), (513, 1024)):
        rows = []
        for n in range(lo, cap + 1):
            kk = k[:, :, :n].contiguous()
            vv = v[:, :, :n].contiguous()
            ref = F.scaled_dot_product_attention(q, kk, vv, enable_gqa=True)
            rows.append(compare(q, kk, vv, ref, cap, grouped_op))
        report["synthetic"].append(
            {"min": lo, "max": cap, "diffs": dict(zip(keys, torch.stack(rows).sum(0).tolist(), strict=True))}
        )
        print(report["synthetic"][-1], flush=True)

    model = Qwen3TTSModel.from_pretrained(
        str(Path(os.environ["VDS_MODELS"]) / probe.REVS["VoiceDesign"]),
        device_map="cuda:0",
        dtype=torch.bfloat16,
        attn_implementation="sdpa",
    )
    text, style = fixture.prompt()
    live = []
    original = F.scaled_dot_product_attention

    def observe(query, key, value, *args, **kwargs):
        output = original(query, key, value, *args, **kwargs)
        if query.shape[2] == 1 and key.shape[2] > 24:
            live.append((query.clone(), key.clone(), value.clone(), output.clone()))
        return output

    class End(Exception):
        pass

    with (
        patch.object(F, "scaled_dot_product_attention", observe),
        patch.object(model.model.speech_tokenizer, "decode", side_effect=End()),
    ):
        torch.manual_seed(101)
        try:
            model.generate_voice_design(text=text, instruct=style, language="auto", max_new_tokens=11)
        except End:
            pass
    if len(live) != 280:
        raise RuntimeError("Expected 10 frames and 28 layers each")
    rows = torch.stack([compare(*sample, 512, grouped_op) for sample in live]).cpu()
    first = int(rows[:, 4].nonzero()[0].item())
    report["live"] = {
        "layers": 28,
        "frames": 10,
        "first_frame_zero_based": first // 28,
        "first_layer_zero_based": first % 28,
        "first_length": live[first][1].shape[2],
        "first_diffs": dict(zip(keys, rows[first].tolist(), strict=True)),
        "diffs": dict(zip(keys, rows.sum(0).tolist(), strict=True)),
    }
    print(report["live"], flush=True)
    args.out.write_text(json.dumps(report, indent=2) + "\n", "utf8")
    for item in [*report["synthetic"], report["live"]]:
        if any(item["diffs"][k] for k in ["reconstruction", "scores", "softmax", "aligned_bf16", keys[-1]]):
            raise RuntimeError("Unexpected divergence")


if __name__ == "__main__":
    main()
