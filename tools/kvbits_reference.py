"""Generate an optional CPU parity fixture using the upstream KVBits checkout."""
import argparse
import torch
from kvbits.cache import Codec, KVBitsCache


def generate(checkpoint, output):
    torch.manual_seed(42)
    torch.set_num_threads(2)
    codec = Codec.load(checkpoint, device="cpu")
    cache = KVBitsCache(codec, max_len=256, dtype=torch.float16)
    h = codec.e_bias.repeat(3, 1)
    with open(output, "wb") as out:
        for i in range(36):
            k, v = torch.randn(2, 3, 8, 128, dtype=torch.float16)
            for x in (k, v):
                x.numpy().astype("<f2").tofile(out)
            codec.encode_layer_into(h, i, k, v, torch.arange(4, 7))
        packed = codec.quantize_pack(h)
        packed.numpy().tofile(out)
        cache.Zp[0, 4:7] = packed
        for i in (0, 35):
            q = torch.randn(32, 128)
            q.numpy().astype("<f4").tofile(out)
            for x in (cache.kx, cache.vx):
                x[i, 0].normal_()
                x[i, 0].transpose(0, 1).numpy().astype("<f2").tofile(out)
            result = cache._attend_cpu(i, 0, q, 7)
            result.numpy().astype("<f4").tofile(out)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("checkpoint")
    parser.add_argument("output")
    args = parser.parse_args()
    generate(args.checkpoint, args.output)
