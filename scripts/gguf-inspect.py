#!/usr/bin/env python3
"""Prints a GGUF file's metadata and a census of its tensor types.

Reads only the header, so it works on a partial download too (e.g. the first
16 MB fetched with `curl -r 0-16000000`), as long as the header fits.

Usage: python3 -I scripts/gguf-inspect.py FILE.gguf [--tensors]
  --tensors  also list every tensor with its shape and type
"""

import struct
import sys
from collections import Counter

# ggml_type ids from ggml/include/ggml.h (only the ones we have met; others print as numbers).
GGML_TYPES = {
    0: "F32", 1: "F16", 2: "Q4_0", 3: "Q4_1", 6: "Q5_0", 7: "Q5_1", 8: "Q8_0",
    10: "Q2_K", 11: "Q3_K", 12: "Q4_K", 13: "Q5_K", 14: "Q6_K", 15: "Q8_K",
    16: "IQ2_XXS", 17: "IQ2_XS", 18: "IQ3_XXS", 19: "IQ1_S", 20: "IQ4_NL",
    21: "IQ3_S", 22: "IQ2_S", 23: "IQ4_XS", 29: "IQ1_M", 30: "BF16",
    39: "MXFP4", 40: "NVFP4", 43: "F8_E4M3",
}
SCALARS = {0: "<B", 1: "<b", 2: "<H", 3: "<h", 4: "<I", 5: "<i", 6: "<f", 7: "<?",
           10: "<Q", 11: "<q", 12: "<d"}
STRING, ARRAY = 8, 9
MAX_SHOWN_ARRAY = 16
MAX_SHOWN_STRING = 120


class Reader:
    def __init__(self, f):
        self.f = f

    def unpack(self, fmt):
        return struct.unpack(fmt, self.f.read(struct.calcsize(fmt)))

    def string(self):
        (n,) = self.unpack("<Q")
        return self.f.read(n).decode("utf-8", "replace")

    def value(self, t):
        if t in SCALARS:
            return self.unpack(SCALARS[t])[0]
        if t == STRING:
            return self.string()
        if t == ARRAY:
            (et,) = self.unpack("<I")
            (n,) = self.unpack("<Q")
            items = [self.value(et) for _ in range(n)]
            return items if n <= MAX_SHOWN_ARRAY else f"[array of {n}]"
        raise ValueError(f"unknown GGUF value type {t}")


def main():
    args = [a for a in sys.argv[1:] if not a.startswith("--")]
    if len(args) != 1:
        sys.exit(__doc__)
    show_tensors = "--tensors" in sys.argv

    with open(args[0], "rb") as f:
        r = Reader(f)
        if f.read(4) != b"GGUF":
            sys.exit("not a GGUF file")
        (version,) = r.unpack("<I")
        n_tensors, n_kv = r.unpack("<QQ")
        print(f"GGUF v{version}: {n_tensors} tensors, {n_kv} metadata keys\n")

        for _ in range(n_kv):
            key = r.string()
            (t,) = r.unpack("<I")
            v = r.value(t)
            if isinstance(v, str) and len(v) > MAX_SHOWN_STRING:
                v = v[:MAX_SHOWN_STRING] + "..."
            print(f"{key} = {v}")

        census = Counter()
        tensors = []
        for _ in range(n_tensors):
            name = r.string()
            (nd,) = r.unpack("<I")
            dims = r.unpack(f"<{nd}Q")
            t, _offset = r.unpack("<IQ")
            type_name = GGML_TYPES.get(t, str(t))
            census[type_name] += 1
            tensors.append((name, list(dims), type_name))

    print("\ntensor types:")
    for type_name, count in census.most_common():
        print(f"  {type_name:8} {count}")
    if show_tensors:
        print()
        for name, dims, type_name in tensors:
            print(f"{name}\t{dims}\t{type_name}")


if __name__ == "__main__":
    main()
