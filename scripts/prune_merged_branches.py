#!/usr/bin/env python3
"""Safe, dry-run-by-default cleanup utility for merged remote Git branches.

Lists remote branches already merged into the target base ref (default:
``origin/main``) while protecting critical branches (``main``, ``master``,
``HEAD``, ``develop``, ``release/*``, and any user-specified ``--keep``
patterns).

By default this script performs **no** destructive operations. Pass
``--execute`` explicitly to delete the listed branches on the remote.

Usage:
    python3 scripts/prune_merged_branches.py
    python3 scripts/prune_merged_branches.py --json
    python3 scripts/prune_merged_branches.py --remote origin --base origin/main --prefix stitch/
    python3 scripts/prune_merged_branches.py --execute --batch-size 25
"""

from __future__ import annotations

import argparse
import fnmatch
import json
import subprocess
import sys
from pathlib import Path
from typing import Iterable, Sequence

DEFAULT_PROTECTED_PATTERNS: tuple[str, ...] = (
    "HEAD",
    "main",
    "master",
    "develop",
    "release/*",
    "hotfix/*",
)


def parse_remote_branches(raw_output: str, remote: str) -> list[str]:
    """Parse ``git branch -r`` output into clean branch names without ``<remote>/``."""
    prefix = f"{remote}/"
    branches: list[str] = []
    seen: set[str] = set()
    for raw_line in raw_output.splitlines():
        line = raw_line.strip()
        if not line or "->" in line:
            continue
        if line.startswith("* "):
            line = line[2:].strip()
        if not line.startswith(prefix):
            continue
        name = line[len(prefix):].strip()
        if name and name not in seen:
            seen.add(name)
            branches.append(name)
    return branches


def filter_prunable_branches(
    merged_branches: Iterable[str],
    *,
    base_branch: str = "main",
    protected_patterns: Sequence[str] = DEFAULT_PROTECTED_PATTERNS,
    extra_keep: Sequence[str] = (),
    only_prefix: str = "",
) -> tuple[list[str], list[str]]:
    """Split merged branches into ``(prunable, skipped)`` lists."""
    patterns = tuple(protected_patterns) + (base_branch,) + tuple(extra_keep)
    prunable: list[str] = []
    skipped: list[str] = []
    for branch in merged_branches:
        if any(fnmatch.fnmatchcase(branch, pat) for pat in patterns):
            skipped.append(branch)
            continue
        if only_prefix and not branch.startswith(only_prefix):
            skipped.append(branch)
            continue
        prunable.append(branch)
    return prunable, skipped


def _run_git(args: Sequence[str], cwd: Path) -> subprocess.CompletedProcess[str]:
    return subprocess.run(
        ["git", *args],
        cwd=str(cwd),
        capture_output=True,
        text=True,
        check=False,
    )


def discover_branches(
    repo_dir: Path,
    *,
    remote: str = "origin",
    base_ref: str = "origin/main",
    fetch: bool = False,
) -> tuple[list[str], list[str]]:
    """Return ``(merged_branches, unmerged_branches)`` on ``remote``."""
    if fetch:
        proc = _run_git(["fetch", "--prune", remote], cwd=repo_dir)
        if proc.returncode != 0:
            raise RuntimeError(f"git fetch failed: {proc.stderr.strip()}")

    merged_proc = _run_git(["branch", "-r", "--merged", base_ref], cwd=repo_dir)
    if merged_proc.returncode != 0:
        raise RuntimeError(f"git branch -r --merged {base_ref} failed: {merged_proc.stderr.strip()}")

    unmerged_proc = _run_git(["branch", "-r", "--no-merged", base_ref], cwd=repo_dir)
    if unmerged_proc.returncode != 0:
        raise RuntimeError(f"git branch -r --no-merged {base_ref} failed: {unmerged_proc.stderr.strip()}")

    merged = parse_remote_branches(merged_proc.stdout, remote)
    unmerged = parse_remote_branches(unmerged_proc.stdout, remote)
    return merged, unmerged


def delete_remote_branches(
    repo_dir: Path,
    remote: str,
    branches: Sequence[str],
    *,
    batch_size: int = 25,
) -> tuple[list[str], list[dict[str, str]]]:
    """Delete ``branches`` on ``remote`` in batches. Returns ``(deleted, errors)``."""
    deleted: list[str] = []
    errors: list[dict[str, str]] = []
    step = max(1, int(batch_size))
    for i in range(0, len(branches), step):
        batch = list(branches[i : i + step])
        proc = _run_git(["push", remote, "--delete", *batch], cwd=repo_dir)
        if proc.returncode == 0:
            deleted.extend(batch)
        else:
            errors.append(
                {
                    "branches": ", ".join(batch),
                    "stderr": proc.stderr.strip() or proc.stdout.strip(),
                }
            )
    return deleted, errors


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Inspect or safely prune remote branches already merged into main (dry-run by default)."
    )
    parser.add_argument("--repo", default=".", help="Path to git repository (default: current directory).")
    parser.add_argument("--remote", default="origin", help="Remote name to inspect (default: origin).")
    parser.add_argument("--base", default="origin/main", help="Base ref to check merge status against (default: origin/main).")
    parser.add_argument("--prefix", default="", help="Only prune branches starting with this prefix (e.g. 'stitch/').")
    parser.add_argument(
        "--keep",
        action="append",
        default=[],
        help="Additional glob pattern(s) to protect from deletion (repeatable).",
    )
    parser.add_argument("--fetch", action="store_true", help="Run 'git fetch --prune <remote>' before inspecting.")
    parser.add_argument("--batch-size", type=int, default=25, help="Branches per 'git push --delete' call (default: 25).")
    parser.add_argument(
        "--execute",
        action="store_true",
        help="Actually delete prunable remote branches. Without this flag, runs in dry-run mode.",
    )
    parser.add_argument("--json", action="store_true", help="Output structured JSON report.")
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    repo_dir = Path(args.repo).resolve()
    base_branch = args.base.split("/", 1)[1] if "/" in args.base else args.base

    try:
        merged, unmerged = discover_branches(
            repo_dir,
            remote=args.remote,
            base_ref=args.base,
            fetch=args.fetch,
        )
    except RuntimeError as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2

    prunable, skipped = filter_prunable_branches(
        merged,
        base_branch=base_branch,
        extra_keep=args.keep,
        only_prefix=args.prefix,
    )

    deleted: list[str] = []
    errors: list[dict[str, str]] = []
    mode = "dry-run"
    if args.execute and prunable:
        mode = "execute"
        deleted, errors = delete_remote_branches(
            repo_dir,
            args.remote,
            prunable,
            batch_size=args.batch_size,
        )

    payload = {
        "mode": mode,
        "remote": args.remote,
        "base": args.base,
        "total_merged": len(merged),
        "total_unmerged": len(unmerged),
        "prunable_count": len(prunable),
        "skipped_count": len(skipped),
        "prunable": prunable,
        "unmerged": unmerged,
        "deleted_count": len(deleted),
        "errors": errors,
    }

    if args.json:
        print(json.dumps(payload, indent=2, ensure_ascii=False))
    else:
        print(f"Mode: {mode} | remote={args.remote} | base={args.base}")
        print(
            f"Merged: {len(merged)} | Prunable: {len(prunable)} | "
            f"Protected/Filtered: {len(skipped)} | Unmerged (kept): {len(unmerged)}"
        )
        if unmerged:
            print("\nUnmerged branches (never deleted):")
            for b in unmerged:
                print(f"  - {b}")
        if prunable:
            preview = prunable[:10]
            print(f"\nPrunable merged branches (showing {len(preview)} of {len(prunable)}):")
            for b in preview:
                print(f"  - {b}")
            if len(prunable) > len(preview):
                print(f"  ... and {len(prunable) - len(preview)} more")
        if mode == "dry-run" and prunable:
            print("\nDry-run only: re-run with --execute to delete these merged remote branches.")
        elif mode == "execute":
            print(f"\nDeleted {len(deleted)} branch(es); {len(errors)} batch error(s).")

    return 1 if errors else 0


if __name__ == "__main__":
    raise SystemExit(main())
