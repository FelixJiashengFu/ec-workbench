"""Package only the WaveLens public demo. Never publish the desktop server or its data."""

from __future__ import annotations

import argparse
import hashlib
import shutil
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
STATIC = ROOT / "app/static"
BROWSER_FILES = (
    "wavelens.html",
    "theme.css",
    "theme.js",
    "vendor/3dmol-3.0.0.js",
    "vendor/LICENSES.txt",
    "wavelens/mark.svg",
    "wavelens/workbench.css",
    "wavelens/NOTICE.txt",
)
MODULES = (
    "start",
    "ui",
    "worker",
    "model",
    "cube",
    "formats",
    "gto",
    "field",
    "surface",
    "slice",
    "viewer",
    "inspect",
    "dialogs",
    "capability",
    "calculate",
    "sto3g",
    "rhf",
    "solve",
    "aim",
    "logs",
    "batch",
)
SAMPLES = ("butadiene", "formaldehyde", "water", "oxygen", "pyridine")


def package(destination: Path) -> dict[str, str]:
    if destination.exists() and any(destination.iterdir()):
        raise ValueError("Select a new, empty directory for the public site.")
    files = [
        *BROWSER_FILES,
        *(f"wavelens/{name}.mjs" for name in MODULES),
        *(f"wavelens/samples/{name}.json" for name in SAMPLES),
    ]
    manifest = {}
    for asset in files:
        src = STATIC / asset
        if src.is_symlink() or src.resolve() != STATIC.resolve() / asset:
            raise ValueError(f"Public asset must be a regular file: {asset}")
        name = asset if asset != "wavelens.html" else "index.html"
        target = destination / name
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(src, target)
        manifest[name] = hashlib.sha256(target.read_bytes()).hexdigest()
    (destination / "SHA256SUMS").write_text(
        "".join(f"{sha}  {name}\n" for name, sha in sorted(manifest.items())), encoding="ascii", newline="\n"
    )
    return manifest


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("destination", type=Path)
    args = parser.parse_args()
    print(f"Packaged {len(package(args.destination))} verified paths in {args.destination}")
