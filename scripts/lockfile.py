#!/usr/bin/env python3
"""Regenerate or check tracked lockfiles against the source set CI resolves.

The Atlas overlay can redirect external crates to local paths. Such packages
lose their registry source and checksum. Inspect each external package in
both lockfiles, then run locked Cargo metadata outside the overlay to check
the actual dependency graph. The pre-commit hook checks the staged blob only.

# Usage

    scripts/lockfile.py --check         # verify committed locks
    scripts/lockfile.py --check-staged  # fast index-only check, for pre-commit
    scripts/lockfile.py --regenerate    # rewrite it correctly (needs network)
"""

from __future__ import annotations

import argparse
import re
import subprocess
import sys
import tempfile
import tomllib
from pathlib import Path

REPOSITORY = Path(__file__).resolve().parent.parent
LOCK_TARGETS = (
    (
        "workspace",
        REPOSITORY / "Cargo.lock",
        REPOSITORY / "Cargo.toml",
        "Cargo.lock",
    ),
    (
        "fuzz",
        REPOSITORY / "fuzz" / "Cargo.lock",
        REPOSITORY / "fuzz" / "Cargo.toml",
        "fuzz/Cargo.lock",
    ),
)

PROVIDERS = {"mnemosyne-memory", "mnemosyne-memory-core", "themis-topology", "melinoe"}
REGISTRY = "registry+https://github.com/rust-lang/crates.io-index"


def source_errors(raw: str) -> list[str]:
    """Detect path overlays even if only one dependency was redirected."""
    packages = tomllib.loads(raw)["package"]
    missing = PROVIDERS.difference(package["name"] for package in packages)
    errors = [f"missing provider {name}" for name in sorted(missing)]
    for package in packages:
        name = package["name"]
        source = package.get("source")
        if source is None and name.startswith("moirai-"):
            continue
        if source != REGISTRY or not re.fullmatch("[0-9a-f]{64}", package.get("checksum", "")):
            errors.append(f"{name} lacks the crates.io source or checksum")
    return errors


def run_outside_the_overlay(
    arguments: list[str], manifest: Path
) -> subprocess.CompletedProcess[str]:
    """Run cargo with a working directory outside the stack root.

    Cargo resolves `.cargo/config.toml` by walking up from the working
    directory, never from `--manifest-path`, so this is what excludes the
    overlay. Running from the repository itself would silently include it.
    """
    with tempfile.TemporaryDirectory() as neutral_directory:
        return subprocess.run(
            ["cargo", *arguments, "--manifest-path", str(manifest)],
            cwd=neutral_directory,
            capture_output=True,
            # `text=True` alone decodes with the locale codepage. Cargo emits
            # UTF-8, so on a Windows console (cp1252) subprocess's reader thread
            # dies on the first byte it cannot map and the captured stream is
            # lost. The verdict survives -- it comes from `returncode` -- but the
            # message explaining a failure does not, which is the one moment it
            # is needed.
            encoding="utf-8",
            errors="replace",
            check=False,
        )


def check() -> int:
    status = 0
    for label, lockfile, manifest, _relative in LOCK_TARGETS:
        if not lockfile.is_file():
            print(f"error: {label} lockfile {lockfile} does not exist", file=sys.stderr)
            status = 1
            continue

        errors = source_errors(lockfile.read_text(encoding="utf-8"))
        if errors:
            print(f"error: {label} lockfile: {', '.join(errors)}", file=sys.stderr)
            status = 1
            continue

        completed = run_outside_the_overlay(
            ["metadata", "--locked", "--format-version", "1", "--all-features"],
            manifest,
        )
        if completed.returncode != 0:
            print(
                f"error: the committed {label} lockfile does not resolve under "
                f"--locked.\n{completed.stderr.strip()}",
                file=sys.stderr,
            )
            status = 1
            continue

        print(f"{label} lockfile resolves under --locked with registry providers.")
    return status


def check_staged() -> int:
    """Check staged sources without resolving packages or reading unstaged edits."""
    for label, _lockfile, _manifest, relative in LOCK_TARGETS:
        staged = subprocess.run(
            ["git", "diff", "--cached", "--name-only", "--", relative],
            capture_output=True,
            encoding="utf-8",
            errors="replace",
            check=False,
        )
        if staged.returncode != 0 or not staged.stdout.strip():
            continue

        blob = subprocess.run(
            ["git", "show", f":{relative}"],
            capture_output=True,
            encoding="utf-8",
            errors="replace",
            check=False,
        )
        if blob.returncode != 0:
            print(f"error: cannot read staged {relative}", file=sys.stderr)
            return 1
        errors = source_errors(blob.stdout)
        if errors:
            print(f"error: staged {label} lockfile: {', '.join(errors)}", file=sys.stderr)
            return 1
    return 0


def regenerate() -> int:
    for label, _lockfile, manifest, _relative in LOCK_TARGETS:
        completed = run_outside_the_overlay(["generate-lockfile"], manifest)
        if completed.returncode != 0:
            print(
                f"error: {label} lockfile regeneration failed:\n{completed.stderr.strip()}",
                file=sys.stderr,
            )
            return 1
        print(f"{label} lockfile regenerated outside the overlay.")
    return check()


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--check", action="store_true", help="verify the committed lock")
    mode.add_argument("--regenerate", action="store_true", help="rewrite the lock correctly")
    mode.add_argument(
        "--check-staged",
        action="store_true",
        help="fast structural check of the staged lock, for pre-commit",
    )
    arguments = parser.parse_args()
    if arguments.regenerate:
        return regenerate()
    if arguments.check_staged:
        return check_staged()
    return check()


if __name__ == "__main__":
    raise SystemExit(main())
