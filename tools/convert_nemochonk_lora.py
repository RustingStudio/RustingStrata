#!/usr/bin/env python3
"""Convert a PEFT LoRA adapter for NemoChonk to the GGUF form `--lora` reads (docs/LORA.md).

    tools/convert_nemochonk_lora.py ADAPTER_DIR MODEL.gguf OUT.gguf

ADAPTER_DIR holds adapter_config.json and adapter_model.safetensors. MODEL.gguf is any GGUF of the base model: only its header is
read, for the shapes and for which blocks have which matrices. Needs numpy; the adapter's files are read as data, nothing of
them runs.

Names. The checkpoint's own (`layers.N.attention.wq`, `layers.N.shared_experts.w1`) count every mixer and every FFN as a
layer (0 to 71 for 40 blocks); the transformers ones (`layers.N.mixer.q_proj`, `layers.N.self_attn.in_proj_qkv`) count
blocks. A projection trained as one (`in_proj_qkv`) is cut into q, k and v, which keep its A.

Rows. The GGUF stores k, v and beta of a recurrent block by [update][head], the checkpoint by [head][update]
(`_reorder_updates` in llama.cpp's conversion/nemochonk.py), so the rows of B move the same way.

Strength. The factor of every target, alpha / rank or with rsLoRA alpha / sqrt(rank), with `alpha_pattern` and `rank_pattern`,
goes into `adapter.lora.alpha` (applied as alpha / rank); a target whose factor differs has the rest of it in B.

A tensor that finds no place in the model is an error.
"""
from __future__ import annotations

import json
import math
import re
import struct
import sys
from pathlib import Path

import numpy as np

UPDATES = 3  # Householder updates a token in a recurrent block

# Module name in the adapter -> matrix of the GGUF block. `qkv` is cut into three.
MODULES = {
    "attention.wq": "attn_q", "attention.wk": "attn_k", "attention.wv": "attn_v", "attention.wo": "attn_output",
    "attention.wo_gate": "attn_gate", "attention.w_decay": "ssm_alpha", "attention.w_beta": "ssm_beta",
    "attention.indexer.wq_b": "indexer.attn_q_b", "attention.indexer.wk": "indexer.attn_k", "attention.indexer.weights_proj": "indexer.proj",
    "ffn.ffn.w1": "ffn_up", "ffn.ffn.w2": "ffn_down", "shared_experts.w1": "ffn_up_shexp", "shared_experts.w2": "ffn_down_shexp",
    "routed_expert_down_proj": "ffn_latent_down", "routed_expert_up_proj": "ffn_latent_up",
}
for _m in ("mixer", "self_attn"):
    MODULES |= {f"{_m}.q_proj": "attn_q", f"{_m}.k_proj": "attn_k", f"{_m}.v_proj": "attn_v", f"{_m}.o_proj": "attn_output",
                f"{_m}.out_proj": "attn_output", f"{_m}.in_proj_z": "attn_gate", f"{_m}.in_proj_qkv": "qkv"}
MODULES |= {"mlp.shared_experts.up_proj": "ffn_up_shexp", "mlp.shared_experts.down_proj": "ffn_down_shexp",
            "mlp.up_proj": "ffn_up", "mlp.down_proj": "ffn_down"}


def gguf_header(path: Path) -> tuple[dict, dict[str, list[int]]]:
    """Metadata and the shape of every tensor (GGUF order: columns first)."""
    with open(path, "rb") as f:
        def r(fmt: str):
            return struct.unpack("<" + fmt, f.read(struct.calcsize("<" + fmt)))[0]

        def text() -> str:
            return f.read(r("Q")).decode("utf-8", "replace")

        plain = {0: "B", 1: "b", 2: "H", 3: "h", 4: "I", 5: "i", 6: "f", 7: "?", 10: "Q", 11: "q", 12: "d"}

        def value(t: int):
            if t == 8:
                return text()
            if t == 9:
                of, n = r("I"), r("Q")
                return [value(of) for _ in range(n)]
            return r(plain[t])

        if f.read(4) != b"GGUF":
            raise SystemExit(f"{path} is not a GGUF file")
        r("I")
        n_tensors, n_kv = r("Q"), r("Q")
        meta = {}
        for _ in range(n_kv):
            key = text()
            meta[key] = value(r("I"))
        shapes = {}
        for _ in range(n_tensors):
            name = text()
            shapes[name] = [r("Q") for _ in range(r("I"))]
            r("I"), r("Q")
        return meta, shapes


def safetensors(path: Path) -> dict[str, np.ndarray]:
    raw = np.memmap(path, dtype=np.uint8, mode="r")
    n = int(raw[:8].view("<u8")[0])
    head = json.loads(raw[8:8 + n].tobytes())
    out = {}
    for name, t in head.items():
        if name == "__metadata__":
            continue
        a, b = t["data_offsets"]
        data = raw[8 + n + a:8 + n + b]
        if t["dtype"] == "BF16":
            v = (data.view("<u2").astype(np.uint32) << 16).view(np.float32)
        elif t["dtype"] in ("F16", "F32", "F64"):
            v = data.view({"F16": "<f2", "F32": "<f4", "F64": "<f8"}[t["dtype"]]).astype(np.float32)
        else:
            raise SystemExit(f"{name}: type {t['dtype']} is not supported")
        if not np.isfinite(v).all():
            raise SystemExit(f"{name} holds values that are not finite")
        out[name] = v.reshape(t["shape"])
    return out


def by_pattern(patterns: dict, module: str, default):
    """PEFT's rule: the first key that is the module's name or its end."""
    for key, v in (patterns or {}).items():
        if re.match(rf"(.*\.)?({key})$", module):
            return v
    return default


def convert(tensors: dict[str, np.ndarray], cfg: dict, meta: dict, shapes: dict[str, list[int]]) -> tuple[dict[str, np.ndarray], float]:
    if meta.get("general.architecture") != "nemochonk":
        raise SystemExit("the model is not a NemoChonk GGUF")
    if cfg.get("peft_type") != "LORA" or cfg.get("use_dora") or cfg.get("bias", "none") != "none" or cfg.get("modules_to_save") or cfg.get("lora_bias"):
        raise SystemExit("only plain LoRA adapters: no DoRA, no biases, no whole modules")
    blocks = meta["nemochonk.block_count"] - meta.get("nemochonk.nextn_predict_layers", 0)
    recurrent = [f"blk.{i}.ssm_alpha.weight" in shapes for i in range(blocks)]
    heads = meta["nemochonk.ssm.group_count"]
    # The checkpoint's layer numbers: one for the mixer of a block and one for its FFN, where it has one.
    checkpoint = [i for i in range(blocks) for _ in range(1 + (f"blk.{i}.ffn_norm.weight" in shapes))]

    def factor(module: str, rank: int) -> float:
        alpha = by_pattern(cfg.get("alpha_pattern"), module, cfg["lora_alpha"])
        return alpha / (math.sqrt(rank) if cfg.get("use_rslora") else rank)

    base = factor("", cfg["r"])
    out: dict[str, np.ndarray] = {}
    pairs: dict[str, dict[str, np.ndarray]] = {}
    for name, v in tensors.items():
        m = re.fullmatch(r"(.+)\.lora_(A|B)(?:\.default)?\.weight", name)
        if not m:
            raise SystemExit(f"{name}: not a LoRA factor")
        pairs.setdefault(m[1].removeprefix("base_model.model."), {})[m[2]] = v
    for module, ab in sorted(pairs.items()):
        m = re.fullmatch(r"(?:.*\.)?layers\.(\d+)\.(.+)", module)
        if not m or m[2] not in MODULES or set(ab) != {"A", "B"}:
            raise SystemExit(f"{module}: no place for it in the model")
        a, b, index, kind = ab["A"], ab["B"], int(m[1]), MODULES[m[2]]
        own = m[2].startswith(("attention.", "shared_experts.", "ffn.ffn.", "routed_expert_"))
        if index >= (len(checkpoint) if own else blocks):
            raise SystemExit(f"{module}: the model has no layer {index}")
        block, rank = checkpoint[index] if own else index, a.shape[0]
        # What `alpha / rank` of the file leaves of this target's factor.
        b = b * np.float32(factor(module, rank) * rank / (base * cfg["r"]))
        kinds = ["attn_q", "attn_k", "attn_v"] if kind == "qkv" else [kind]
        at = 0
        for k in kinds:
            name = f"blk.{block}.{k}.weight"
            if name not in shapes:
                raise SystemExit(f"{module}: the model has no {name}")
            cols, rows = shapes[name][:2]  # some files give [cols, rows, 1, 1]
            part = b[at:at + rows]
            at += rows
            if a.shape != (rank, cols) or part.shape != (rows, rank):
                raise SystemExit(f"{module}: A {a.shape} and B {b.shape} do not fit {name} of {rows} x {cols}")
            if recurrent[block] and k in ("attn_k", "attn_v", "ssm_beta"):
                part = part.reshape(heads, UPDATES, -1, rank).swapaxes(0, 1).reshape(rows, rank)
            if f"{name}.lora_a" in out:
                raise SystemExit(f"{module}: {name} is there twice")
            out[f"{name}.lora_a"], out[f"{name}.lora_b"] = a, part
        if at != b.shape[0]:
            raise SystemExit(f"{module}: B has {b.shape[0]} rows, the model's matrices {at}")
    return out, base * cfg["r"]


def write_gguf(path: Path, tensors: dict[str, np.ndarray], alpha: float) -> None:
    def text(s: str) -> bytes:
        return struct.pack("<Q", len(s.encode())) + s.encode()

    kv = [text(k) + struct.pack("<I", 8) + text(v) for k, v in
          (("general.type", "adapter"), ("general.architecture", "nemochonk"), ("adapter.type", "lora"))]
    kv.append(text("adapter.lora.alpha") + struct.pack("<If", 6, alpha))
    head = b"GGUF" + struct.pack("<IQQ", 3, len(tensors), len(kv)) + b"".join(kv)
    at = 0
    for name, v in tensors.items():
        head += text(name) + struct.pack("<I", v.ndim) + b"".join(struct.pack("<Q", d) for d in reversed(v.shape)) + struct.pack("<IQ", 0, at)
        at += -(-v.nbytes // 32) * 32
    with open(path, "wb") as f:
        f.write(head + bytes(-len(head) % 32))
        for v in tensors.values():
            f.write(np.ascontiguousarray(v, dtype="<f4").tobytes())
            f.write(bytes(-v.nbytes % 32))


def main() -> None:
    if len(sys.argv) != 4:
        raise SystemExit(__doc__)
    src, model, dst = Path(sys.argv[1]), Path(sys.argv[2]), Path(sys.argv[3])
    cfg = json.loads((src / "adapter_config.json").read_text())
    meta, shapes = gguf_header(model)
    out, alpha = convert(safetensors(src / "adapter_model.safetensors"), cfg, meta, shapes)
    write_gguf(dst, out, alpha)
    names = [n.removesuffix(".lora_a") for n in out if n.endswith(".lora_a")]
    kinds: dict[str, int] = {}
    for n in names:
        kinds[n.split(".", 2)[2]] = kinds.get(n.split(".", 2)[2], 0) + 1
    print(f"{dst}: {len(names)} matrices, alpha {alpha:g}: " + ", ".join(f"{v} {k}" for k, v in sorted(kinds.items())))


if __name__ == "__main__":
    main()
