# Write tests/fixtures/mxfp8_rounded.{raw,mxfp8}: BF16 blocks of 32 (edge cases, then random ones) and their MXFP8 bytes as
# papillon's tools/convert_nemochonk_mxfp8.py rounds them (independent of our Rust port).
# Usage: python -I tools/gen_mxfp8_rounded.py <convert_nemochonk_mxfp8.py> <out_dir> [random blocks]
import importlib.util
import pathlib
import sys

import numpy as np

sys.dont_write_bytecode = True  # no __pycache__ beside the converter
spec = importlib.util.spec_from_file_location("converter", sys.argv[1])
conv = importlib.util.module_from_spec(spec)
sys.modules["converter"] = conv  # its dataclasses look their module up
spec.loader.exec_module(conv)
rng = np.random.default_rng(5)
u16 = lambda *v: np.resize(np.array(v, dtype=np.uint16), 32)
edge = [
    u16(0), u16(0x8000), u16(0, 0x8000),  # zeros of both signs
    u16(1, 0x8001, 0x7F, 0x80, 0x8080), u16(0x7F, 0x807F),  # subnormal values alone, and beside the least normal one
    u16(0x7F7F, 0xFF7F, 0x7F00, 0x0080, 1), u16(0x7F7F, 0x3F80),  # the largest finite value
    u16(0x43E0, 0xC3E0, 0x3C80, 0x3C7F, 0x3B00), u16(0x43E1, 0x43E0, 0x3C80, 0xBB80),  # 448, and the next value above it
]
# Every BF16 mantissa at each exponent below the block's largest value 256 (0x4380) and 448: all ties, the last normal
# code, the subnormals and what rounds to (minus) zero.
for top in (0x4380, 0x43E0, 0x3FE0):
    base = top & 0x7F80
    vals = np.arange(base - 20 * 128, top, dtype=np.uint16)
    vals = np.concatenate([vals, vals | 0x8000])
    vals = np.resize(vals, -(-len(vals) // 31) * 31).reshape(-1, 31)
    edge += [np.concatenate([[np.uint16(top)], v]) for v in vals]
n = int(sys.argv[3]) if len(sys.argv) > 3 else 64
bits = rng.integers(0, 1 << 16, (n, 32), dtype=np.uint16)  # any bits: scales over the whole range
bits[(bits & 0x7F80) == 0x7F80] &= 0xBFFF
size = rng.normal(size=(n, 32)) * np.exp2(rng.integers(-30, 10, (n, 1))) * np.exp2(rng.integers(-12, 1, (n, 32)))
real = (size.astype("<f4").view(np.uint32) >> 16).astype(np.uint16)
raw = np.concatenate([np.stack(edge), bits, real]).astype("<u2")
x = conv._bf16_rows_to_f32_blocks(raw.tobytes(), len(raw), 32)
out = pathlib.Path(sys.argv[2])
(out / "mxfp8_rounded.raw").write_bytes(raw.tobytes())
(out / "mxfp8_rounded.mxfp8").write_bytes(conv._encode_mxfp8_block_rows(x, 32, None, keep_neg_zero=False))
print(len(raw), "blocks")
