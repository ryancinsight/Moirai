"""Reject tracked regular files with an ELF core-dump header."""

import os
from pathlib import Path
import subprocess
import sys


def is_elf_core(header: bytes) -> bool:
    if len(header) < 18 or header[:4] != b"\x7fELF" or header[4] not in (1, 2):
        return False
    # EI_DATA selects the byte order of the e_type field. EI_VERSION is 1.
    return (header[5:7], header[16:18]) in (
        (b"\x01\x01", b"\x04\x00"),
        (b"\x02\x01", b"\x00\x04"),
    )


def main() -> int:
    git_root = subprocess.check_output(["git", "rev-parse", "--show-toplevel"])
    root = Path(os.fsdecode(git_root.removesuffix(b"\n")))
    entries = subprocess.check_output(["git", "ls-files", "--stage", "-z"], cwd=root)
    found = False
    for entry in filter(None, entries.split(b"\0")):
        metadata, path = entry.split(b"\t", 1)
        if not metadata.startswith((b"100644 ", b"100755 ")):
            continue
        relative = os.fsdecode(path)
        with (root / relative).open("rb") as source:
            if not is_elf_core(source.read(18)):
                continue
        print(f"Tracked ELF core dump: {relative!r}", file=sys.stderr)
        found = True
    if not found:
        print("No tracked ELF core dumps.")
    return int(found)


if __name__ == "__main__":
    sys.exit(main())
