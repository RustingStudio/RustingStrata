"""Check relative inline Markdown links in the tracked guides, without network access."""
from functools import lru_cache
from pathlib import Path
import re
import subprocess
from urllib.parse import unquote, urlsplit

ROOT = Path(__file__).resolve().parents[1]


def lines(path):
    fence = None
    for number, line in enumerate(path.read_text(encoding="utf-8").splitlines(), 1):
        marker = re.match(r"^ {0,3}(`{3,}|~{3,})", line)
        if marker:
            if not fence:
                fence = marker[1]
            elif line.strip().startswith(fence) and not line.strip().strip(fence[0]):
                fence = None
        elif not fence:
            yield number, line


@lru_cache(None)
def anchors(path):
    found = set()
    for _, line in lines(path):
        found.update(re.findall(r'<a (?:name|id)="([^"]+)"', line))
        heading = re.match(r"^#{1,6} +(.+)", line)
        if heading:
            title = re.sub(r"\[([^]]+)\]\([^)]+\)", r"\1", heading[1])
            slug = re.sub(r"[^\w -]", "", title.strip().lower()).replace(" ", "-")
            unique = slug
            i = 0
            while unique in found:
                i += 1
                unique = f"{slug}-{i}"
            found.add(unique)
    return found


def main():
    tracked = subprocess.check_output(["git", "ls-files", "-z"], cwd=ROOT).decode().split("\0")
    files = {ROOT / name for name in tracked if name}
    dirs = {parent for path in files for parent in path.parents if parent.is_relative_to(ROOT)}
    checked = errors = 0
    for path in sorted(files):
        name = path.relative_to(ROOT).as_posix()
        if name != "README.md" and not (name.startswith("docs/") and name.endswith(".md")):
            continue
        for number, line in lines(path):
            for link in re.findall(r"\]\(([^\s)]+)\)", line):
                url = urlsplit(link)
                if url.scheme or url.netloc:
                    continue
                target = (path.parent / unquote(url.path)).resolve() if url.path else path
                checked += 1
                if target in dirs:
                    target /= "README.md"
                    if not url.fragment:
                        continue
                if target not in files or (url.fragment and target.suffix == ".md"
                                           and unquote(url.fragment) not in anchors(target)):
                    print(f"{name}:{number}: broken link {link}")
                    errors += 1
    print(f"{checked} local links, {errors} errors")
    return int(bool(errors))


if __name__ == "__main__":
    raise SystemExit(main())
