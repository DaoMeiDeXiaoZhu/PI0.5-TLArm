#!/usr/bin/env python3
"""Estimate the bytes of one learner->actor weight push for PI0.5 online RL.

Only the safetensors header is read (no weights loaded, no GPU, stdlib only).
The push (push_actor_policy_to_queue_pi05) sends every parameter with
requires_grad=True, uncompressed via torch.save, so bytes ~= trainable params x dtype size.

Trainable-set rules mirror policy.trainable_params in the RECAP config:
  vision_tower layers >= --vision-from, projector, language layers >= --language-from,
  plus the action expert and the small action/time projections.
Embeddings/norms outside the numbered layers are assumptions, see classify()/is_trainable().
The RL critic is NOT in this checkpoint; add it with --extra-params.

Usage:
  python3 estimate_push_bytes.py                       # presets + doc-default breakdown
  python3 estimate_push_bytes.py --vision-from none --language-from none   # custom config
"""
from __future__ import annotations

import argparse
import json
import math
import re
import struct
from collections import defaultdict

DEFAULT_CKPT = (
    "/home/ubuntu/lz/tcb_pi05_pipeline/outputs/lerobot/badcase/039000/"
    "pretrained_model/model.safetensors"
)
DT_BYTES = {"F64": 8, "F32": 4, "F16": 2, "BF16": 2, "I64": 8, "I32": 4, "I16": 2, "I8": 1, "U8": 1, "BOOL": 1}
BANDWIDTHS_MBPS = [100, 1000, 2500, 10000]


def read_header(path: str) -> dict:
    with open(path, "rb") as f:
        n = struct.unpack("<Q", f.read(8))[0]
        header = json.loads(f.read(n))
    header.pop("__metadata__", None)
    return header


def classify(name: str) -> tuple[str, int | None]:
    m = re.search(r"paligemma\.model\.vision_tower\.vision_model\.encoder\.layers\.(\d+)\.", name)
    if m:
        return "vision_layer", int(m.group(1))
    if "paligemma.model.vision_tower" in name:
        return ("vision_embed", None) if ".embeddings." in name else ("vision_post", None)
    if "multi_modal_projector" in name:
        return "projector", None
    m = re.search(r"paligemma\.model\.language_model\.layers\.(\d+)\.", name)
    if m:
        return "lang_layer", int(m.group(1))
    if "paligemma.model.language_model.embed_tokens" in name:
        return "lang_embed", None
    if "paligemma.model.language_model" in name:
        return "lang_norm", None
    if "paligemma.lm_head" in name:
        return "lang_head", None
    if "gemma_expert.lm_head" in name:
        return "expert_head", None
    if "gemma_expert" in name:
        return "expert", None
    return "other", None


def is_trainable(kind: str, idx: int | None, cfg: dict) -> bool:
    v, l = cfg["vision_from"], cfg["language_from"]
    if kind == "vision_layer":
        return v is not None and idx >= v
    if kind == "vision_embed":
        return v == 0
    if kind == "vision_post":
        return v is not None
    if kind == "projector":
        return cfg["projector"]
    if kind == "lang_layer":
        return l is not None and idx >= l
    if kind == "lang_embed":
        return l == 0
    if kind == "lang_norm":
        return l is not None
    if kind == "lang_head":
        return l == 0 and not cfg["tied_lm_head"]
    if kind == "expert":
        return cfg["expert"]
    if kind == "expert_head":
        return cfg["expert"] and cfg["expert_lm_head"]
    return cfg["other"]


def tensor_bytes(info: dict, push_dtype: str) -> tuple[int, int]:
    numel = math.prod(info["shape"])
    if push_dtype == "bf16":
        size = 2
    elif push_dtype == "fp32":
        size = 4
    else:
        size = DT_BYTES[info["dtype"]]
    return numel, numel * size


def compute(header: dict, cfg: dict) -> tuple[int, int, dict]:
    params = nbytes = 0
    by_kind: dict[str, list[int]] = defaultdict(lambda: [0, 0])
    for name, info in header.items():
        kind, idx = classify(name)
        if not is_trainable(kind, idx, cfg):
            continue
        n, b = tensor_bytes(info, cfg["push_dtype"])
        params += n
        nbytes += b
        by_kind[kind][0] += n
        by_kind[kind][1] += b
    extra = int(cfg["extra_params"])
    if extra:
        size = 4 if cfg["push_dtype"] == "fp32" else 2
        params += extra
        nbytes += extra * size
        by_kind["extra(critic)"] = [extra, extra * size]
    return params, nbytes, dict(by_kind)


def fmt_time(sec: float) -> str:
    if sec < 90:
        return f"{sec:.0f} 秒"
    return f"{sec / 60:.1f} 分钟"


def bw_label(mbps: int) -> str:
    return f"{mbps / 1000:g}Gbps" if mbps >= 1000 else f"{mbps}Mbps"


def parse_from(s: str) -> int | None:
    return None if s.lower() in {"none", "null", "-1"} else int(s)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--ckpt", default=DEFAULT_CKPT)
    ap.add_argument("--vision-from", type=parse_from, default=5, help="SigLIP layers >= N trainable; none = frozen")
    ap.add_argument("--language-from", type=parse_from, default=0, help="Gemma layers >= N trainable; none = frozen")
    ap.add_argument("--no-projector", action="store_true", help="freeze multi_modal_projector")
    ap.add_argument("--no-expert", action="store_true", help="freeze the action expert")
    ap.add_argument("--no-other", action="store_true", help="freeze action/time projections")
    ap.add_argument("--untied-lm-head", action="store_true", help="count paligemma lm_head separately (default: tied to embed_tokens)")
    ap.add_argument("--expert-lm-head", action="store_true", help="count gemma_expert.lm_head as trainable (default: excluded)")
    ap.add_argument("--push-dtype", choices=["bf16", "fp32", "native"], default="bf16",
                    help="dtype on the wire; learner uses bf16 when policy.dtype=bfloat16")
    ap.add_argument("--interval-s", type=float, default=120.0, help="push interval in seconds")
    ap.add_argument("--extra-params", type=float, default=0, help="extra params to add, e.g. critic size")
    args = ap.parse_args()

    header = read_header(args.ckpt)
    total_params = sum(math.prod(i["shape"]) for i in header.values())
    n_lang = 1 + max(classify(n)[1] for n in header if classify(n)[0] == "lang_layer")
    n_vis = 1 + max(classify(n)[1] for n in header if classify(n)[0] == "vision_layer")
    print(f"checkpoint: {args.ckpt}")
    print(f"tensors={len(header)}  total params={total_params / 1e9:.3f}B  "
          f"(vision layers={n_vis}, language layers={n_lang})\n")

    base = dict(
        vision_from=args.vision_from, language_from=args.language_from,
        projector=not args.no_projector, expert=not args.no_expert, other=not args.no_other,
        tied_lm_head=not args.untied_lm_head, expert_lm_head=args.expert_lm_head,
        push_dtype=args.push_dtype, extra_params=args.extra_params,
    )

    def preset(**kw):
        c = dict(base)
        c.update(kw)
        return c

    scenarios = [
        ("你指定的配置", base),
        ("文档默认(视觉≥5层+全部语言+专家)", preset(vision_from=5, language_from=0, projector=True, expert=True, other=True)),
        ("冻结视觉,训语言+专家", preset(vision_from=None, language_from=0, projector=False, expert=True, other=True)),
        ("语言后 6 层+专家", preset(vision_from=None, language_from=n_lang - 6, projector=False, expert=True, other=True)),
        ("只训动作专家", preset(vision_from=None, language_from=None, projector=False, expert=True, other=True)),
    ]

    header_cols = ["场景", "可训参数", "单次推送"] + [f"@{bw_label(b)}" for b in BANDWIDTHS_MBPS] + [f"{args.interval_s:.0f}s间隔需"]
    print(" | ".join(header_cols))
    print("-" * 110)
    for label, cfg in scenarios:
        params, nbytes, _ = compute(header, cfg)
        times = [fmt_time(nbytes * 8 / (b * 1e6)) for b in BANDWIDTHS_MBPS]
        need = nbytes * 8 / args.interval_s / 1e6
        print(" | ".join([label, f"{params / 1e9:.2f}B", f"{nbytes / 1e9:.2f} GB"] + times + [f"{need:.0f} Mbps"]))

    print("\n你指定配置的分项明细:")
    params, nbytes, by_kind = compute(header, base)
    for kind, (n, b) in sorted(by_kind.items(), key=lambda x: -x[1][1]):
        print(f"  {kind:<16} {n / 1e6:9.1f}M 参数  {b / 1e9:6.3f} GB")
    print(f"  {'合计':<16} {params / 1e6:9.1f}M 参数  {nbytes / 1e9:6.3f} GB  (push dtype={args.push_dtype})")
    print("\n说明: 耗时按线速计算,未含 gRPC/TCP 开销与序列化耗时;实际会更慢。")


if __name__ == "__main__":
    main()
