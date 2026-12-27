#!/usr/bin/env python3
"""Step 1 of the mat.rs split: move attention, DeltaNet and K/V row methods of Dev into mat/dev/*.rs.

Run from the repository root on an unsplit tree: python3 tools/split_mat.py
Selects functions by name, so it can be rerun on a newer main."""
import re, sys, pathlib

GROUPS = {
    "attn": ("Attention of the own-forward models: MLA, DeepSeek and the lightning indexer.",
             ["attn_rows", "attn_sel", "mla_attn", "mla_attn_on", "mla_with", "ds_attn_on", "mla_prompt", "attn_scratch",
              "idx_score", "idx_attn_rows", "idx_attn_rows_dev", "idx_attn_card", "idx_attn"]),
    "gdn": ("Gated DeltaNet layers.", ["gdn_scan", "gdn_prompt", "gdn_rollback", "gdn_fetch"]),
    "rows": ("Rows kept on a GPU (K/V, indexer keys) and the memory they grow into.",
             ["rows_on_card", "rows_on", "rows_room", "evict_to_arena", "rows_ensure", "make_room", "room_for",
              "rows_growth", "rows_short", "rows_renew", "kv_rows_f16", "rows_up", "forget_rows", "rows_addr",
              "rows_cap", "rows_cut", "rows_held"]),
}
USES = {"attn": "{Backend, Buf, GpuTensor}", "gdn": "GpuTensor", "rows": "Buf"}
FN = re.compile(r"^        (?:pub(?:\([^)]*\))? )?(?:unsafe )?fn (\w+)")


def impl_dev(lines):
    start = lines.index("    impl Dev {")
    end = next(i for i in range(start, len(lines)) if lines[i] == "    }")
    return start, end


def spans(lines):
    """name -> (first, last) of each method of `impl Dev`, with the comments and attributes above it."""
    start, end = impl_dev(lines)
    found, i = {}, start + 1
    while i < end:
        m = FN.match(lines[i])
        if not m:
            i += 1
            continue
        a = i
        while lines[a - 1].startswith(("        //", "        #[")):
            a -= 1
        b = i
        if not (lines[i].count("{") and lines[i].count("{") == lines[i].count("}")):
            b = next(j for j in range(i + 1, end) if lines[j] == "        }")
        found[m.group(1)] = (a, b)
        i = b + 1
    return found


def split(src, exported=()):
    lines = src.split("\n")
    found, files, gone = spans(lines), {}, set()
    for name, (doc, fns) in GROUPS.items():
        body = []
        for f in sorted((f for f in fns if f in found), key=lambda f: found[f]):
            a, b = found[f]
            chunk = lines[a:b + 1]
            if f in exported:
                chunk = [re.sub(r"^        (unsafe )?fn ", r"        pub(super) \1fn ", l) for l in chunk]
            body += chunk
            gone.update(range(a, b + 1))
        head = ["//! " + doc, "", "use super::*;", "use crate::backend::%s;" % USES[name], "", "impl Dev {"]
        # one level less indentation than inside `mod dev`
        files[name] = "\n".join(head + [l[4:] if l.startswith("    ") else l for l in body] + ["}", ""])
    rest = [l for i, l in enumerate(lines) if i not in gone]
    # beside `impl Dev`: the top of `mod dev` is where open PRs add their own `mod` lines
    at = rest.index("    impl Dev {")
    rest[at:at] = ["    mod %s;" % n for n in GROUPS]
    return "\n".join(rest), files


# methods another file calls; the compiler names them (E0624)
EXPORTED = ["rows_on", "rows_on_card", "rows_room", "kv_rows_f16", "rows_up", "room_for"]

if __name__ == "__main__":
    root = pathlib.Path("src/deepseek")
    missing = [f for _, fns in GROUPS.values() for f in fns if f not in spans((root / "mat.rs").read_text().split("\n"))]
    if missing:
        sys.exit("not found in impl Dev: %s" % ", ".join(missing))
    rest, files = split((root / "mat.rs").read_text(), EXPORTED)
    (root / "mat/dev").mkdir(parents=True, exist_ok=True)
    for name, text in files.items():
        (root / "mat/dev" / (name + ".rs")).write_text(text)
    (root / "mat.rs").write_text(rest)
