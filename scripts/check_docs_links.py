"""Validate every relative link in the repository's Markdown files.

Zero third-party dependencies, so it can run in CI before anything is
installed. External URLs, pure anchors and fenced code blocks are ignored.

Usage::

    python scripts/check_docs_links.py              # scan repository root
    python scripts/check_docs_links.py --root DIR  # scan another tree
"""

from __future__ import annotations

import argparse
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
LINK_RE = re.compile(r"\[[^\]]*\]\(([^)]+)\)")
EXTERNAL_PREFIXES = ("http://", "https://", "mailto:", "tel:", "data:", "//")


def extract_links(text: str) -> list[tuple[int, str]]:
    """Return (1-based line number, raw target) for inline Markdown links.

    Fenced code blocks are skipped so shell examples cannot create false
    positives. Image links are covered by the same regular expression.
    """
    links: list[tuple[int, str]] = []
    in_fence = False
    fence_marker = ""
    for lineno, line in enumerate(text.splitlines(), start=1):
        stripped = line.lstrip()
        if stripped.startswith("```") or stripped.startswith("~~~"):
            marker = stripped[:3]
            if not in_fence:
                in_fence, fence_marker = True, marker
            elif marker == fence_marker:
                in_fence = False
            continue
        if in_fence:
            continue
        for match in LINK_RE.finditer(line):
            links.append((lineno, match.group(1).strip()))
    return links


def normalize_target(raw: str) -> str | None:
    """Strip titles, anchors and angle brackets; return None for non-local links."""
    target = raw.strip()
    if target.startswith("<") and ">" in target:
        target = target[1:target.index(">")].strip()
    # Drop an optional Markdown link title, e.g. `file.md "Title"`.
    target = re.sub(r"\s+[\"'][^\"']*[\"']\s*$", "", target).strip()
    if not target or target.startswith("#"):
        return None
    if target.lower().startswith(EXTERNAL_PREFIXES):
        return None
    for sep in ("#", "?"):
        if sep in target:
            target = target.split(sep, 1)[0]
    return target or None


def check_file(md_file: Path) -> list[tuple[Path, int, str]]:
    """Return broken links as (markdown file, line number, raw target)."""
    broken: list[tuple[Path, int, str]] = []
    try:
        text = md_file.read_text(encoding="utf-8")
    except (OSError, UnicodeDecodeError):
        return broken
    for lineno, raw in extract_links(text):
        target = normalize_target(raw)
        if target is None:
            continue
        resolved = (md_file.parent / target).resolve()
        if not resolved.exists():
            broken.append((md_file, lineno, raw))
    return broken


def validate_tree(root: Path = ROOT) -> list[tuple[Path, int, str]]:
    broken: list[tuple[Path, int, str]] = []
    for md_file in sorted(root.rglob("*.md")):
        # Virtual environments and caches are not documentation.
        if any(part in {".git", ".venv", ".venv-wavelens", "venv", "node_modules", "__pycache__"} for part in md_file.parts):
            continue
        broken.extend(check_file(md_file))
    return broken


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=ROOT, help="Repository root to scan")
    args = parser.parse_args()

    broken = validate_tree(args.root)
    if broken:
        print(f"Broken relative links: {len(broken)}")
        for md_file, lineno, raw in broken:
            try:
                shown = md_file.relative_to(args.root)
            except ValueError:
                shown = md_file
            print(f"  {shown}:{lineno} -> {raw}")
        return 1
    print("All relative Markdown links are valid.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
