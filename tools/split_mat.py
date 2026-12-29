#!/usr/bin/env python3
"""The mat.rs split (#655), one step a run, from the repository root: python3 tools/split_mat.py STEP

1: attention, DeltaNet and K/V row methods of Dev into mat/dev/{attn,gdn,rows}.rs
2: the inline tests with their stubs and fixtures into mat/dev/tests.rs
Selects items by name or by #[test], so a step can be rerun on a newer main that does not have it yet."""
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

# step 2: what only the tests use, beside the #[test] functions. The test versions of TIER, tier and tier_set stay:
# they replace items of the same name that Dev uses.
FIXTURES = ["HipStub", "CardMem", "portions_dev", "test_part", "resident_checked", "stub_gpus"]
ITEM = re.compile(r"^    (?:pub(?:\([^)]*\))? )?(?:fn|struct|type|impl(?: \w+ for)?) (\w+)")


def split_tests(src):
    lines = src.split("\n")
    end = lines.index("}", lines.index("pub(crate) mod dev {"))
    body, gone, found, i = [], set(), set(), 0
    while i < end:
        if lines[i] not in ("    #[test]", "    #[cfg(test)]"):
            i += 1
            continue
        a = b = i
        while lines[a - 1].startswith(("    //", "    #[")):
            a -= 1
        while lines[b].startswith(("    //", "    #[")):
            b += 1
        m = ITEM.match(lines[b])
        name = m and m.group(1)
        if not lines[b].endswith((";", "}")):
            b = next(j for j in range(b + 1, end) if lines[j] == "    }")
        if lines[i] == "    #[test]" or name in FIXTURES:
            found.add(name)
            body += [l for l in lines[a:b + 1] if l != "    #[cfg(test)]"]
            gone.update(range(a, b + 1))
        i = b + 1
    missing = [f for f in FIXTURES if f not in found]
    if missing:
        sys.exit("not found in mod dev: %s" % ", ".join(missing))
    rest = []
    for i, l in enumerate(lines):
        # one blank line, not two, where an item between blank lines went
        if i not in gone and not (l == "" and i - 1 in gone and rest[-1] == ""):
            rest.append(l)
    at = rest.index("    impl Dev {")
    rest[at:at] = ["    #[cfg(test)]", "    mod tests;", "    #[cfg(test)]", "    pub(in crate::deepseek) use tests::stub_gpus;"]
    head = ["//! Tests of the GPU offload in `mat::dev`, with the stub backends and fixtures they share.", "", "use super::*;", ""]
    return "\n".join(rest), "\n".join(head + [l[4:] if l.startswith("    ") else l for l in body] + [""])


if __name__ == "__main__":
    root = pathlib.Path("src/deepseek")
    if sys.argv[1:] == ["2"]:
        rest, tests = split_tests((root / "mat.rs").read_text())
        (root / "mat/dev/tests.rs").write_text(tests)
        (root / "mat.rs").write_text(rest)
        sys.exit()
    if sys.argv[1:] != ["1"]:
        sys.exit(__doc__)
    missing = [f for _, fns in GROUPS.values() for f in fns if f not in spans((root / "mat.rs").read_text().split("\n"))]
    if missing:
        sys.exit("not found in impl Dev: %s" % ", ".join(missing))
    rest, files = split((root / "mat.rs").read_text(), EXPORTED)
    (root / "mat/dev").mkdir(parents=True, exist_ok=True)
    for name, text in files.items():
        (root / "mat/dev" / (name + ".rs")).write_text(text)
    (root / "mat.rs").write_text(rest)
