"""Convert the folded lucianbicsi/kvbits-qwen3-4b checkpoint to RustingStrata's KVB1 layout."""
import argparse
import struct
import torch


def convert(source, dest):
    d = torch.load(source, map_location="cpu", weights_only=True)
    expected = dict(r=4096, r_layer=1536, g=256, levels=16, theta=1000000,
                    H_kv=8, H_q=32, d=128, sinks=4, window=128, block=16,
                    cyclic=True, inv_freq=None)
    for key, value in expected.items():
        if d[key] != value:
            raise ValueError(f"unsupported {key}: {d[key]}")
    if any(len(d[k]) != 36 for k in ("layers", "E_f", "sE", "slices")):
        raise ValueError("expected 36 layers")

    def tensor(x, shape, dtype="<f4"):
        if tuple(x.shape) != shape:
            raise ValueError(f"expected {shape}, got {x.shape}")
        x.numpy().astype(dtype, copy=False).tofile(out)

    with open(dest, "wb") as out:
        out.write(b"KVB1Q3-4")
        tensor(d["e_bias"], (4096,))
        for i, layer in enumerate(d["layers"]):
            start = layer["s2"] * 2
            if layer["g2"] != 128 or d["slices"][i] != (256, start, 1280):
                raise ValueError(f"inconsistent slice at layer {i}")
            out.write(struct.pack("<If", start, d["sE"][i]))
            for name in ("sK", "sV"):
                tensor(layer[name], (8,))
            for name in ("mu", "cK_f", "cV_f"):
                tensor(layer[name], (8, 128))
            tensor(d["E_f"][i], (2048, 1536), "<f2")
            tensor(layer["WK"], (8, 128, 1536), "<f2")
            tensor(layer["WV"], (8, 1536, 128), "<f2")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("checkpoint")
    parser.add_argument("output")
    args = parser.parse_args()
    convert(args.checkpoint, args.output)
