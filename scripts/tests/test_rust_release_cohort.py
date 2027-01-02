"""Executable contract for the armed crates.io release cohort.

`rust_release_cohort.json` is the exact package/version selector that the
pending publisher receives; `test_rust_release_workflow.py` pins it in the
workflow's canonical `publish-pending` mapping. Here every selected crate must
match its manifest, its lock entry, the workspace requirement other members
inherit and the joint package gate. At rest the selector is `{}` and the
identity checks have nothing to select.
"""

from __future__ import annotations

import json
import re
import tomllib
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
WORKFLOW = ROOT / ".github" / "workflows" / "rust-release.yml"
COHORT_FILE = Path(__file__).with_name("rust_release_cohort.json")
NAME = re.compile(r"[A-Za-z0-9][A-Za-z0-9_-]*")
VERSION = re.compile(r"(0|[1-9][0-9]*)\.(0|[1-9][0-9]*)\.(0|[1-9][0-9]*)")


def load_cohort(text: str) -> dict[str, str]:
    """A flat name -> version map; a repeated name is an error, not a merge."""
    def unique(pairs: list[tuple[str, object]]) -> dict[str, object]:
        names = [name for name, _ in pairs]
        if len(names) != len(set(names)):
            raise AssertionError(f"duplicate cohort package in {names}")
        return dict(pairs)

    cohort = json.loads(text, object_pairs_hook=unique)
    if not isinstance(cohort, dict):
        raise AssertionError("the cohort must be a JSON object")
    for name, version in cohort.items():
        if not NAME.fullmatch(name) or not isinstance(version, str) or not VERSION.fullmatch(version):
            raise AssertionError(f"not a package name and release version: {name!r}: {version!r}")
    return cohort


def members() -> dict[str, tuple[Path, dict]]:
    """Workspace packages by name, with each manifest's directory."""
    workspace = tomllib.loads((ROOT / "Cargo.toml").read_text(encoding="utf-8"))["workspace"]
    found = {}
    for relative in workspace["members"]:
        manifest = tomllib.loads((ROOT / relative / "Cargo.toml").read_text(encoding="utf-8"))
        found[manifest["package"]["name"]] = (ROOT / relative, manifest["package"])
    return found


class RustReleaseCohortTests(unittest.TestCase):
    def assert_identities(self, cohort: dict[str, str]) -> None:
        packages = members()
        lock = tomllib.loads((ROOT / "Cargo.lock").read_text(encoding="utf-8"))
        local = {p["name"]: p["version"] for p in lock["package"] if "source" not in p}
        dependencies = tomllib.loads((ROOT / "Cargo.toml").read_text(encoding="utf-8"))[
            "workspace"]["dependencies"]
        # Workspace requirements by the package they select (`moirai` is a rename).
        pins = {spec.get("package", key): spec for key, spec in dependencies.items()
                if isinstance(spec, dict) and "path" in spec}
        gate = set(re.findall(r" -p ([A-Za-z0-9_-]+)", WORKFLOW.read_text(encoding="utf-8")))
        for name, version in cohort.items():
            self.assertIn(name, packages, f"{name} is not a workspace member")
            directory, package = packages[name]
            self.assertEqual(package["version"], version, name)
            self.assertIsNot(package.get("publish"), False, f"{name} is not publishable")
            self.assertEqual(local[name], version, f"Cargo.lock disagrees for {name}")
            self.assertEqual(pins[name]["version"], version, f"workspace requirement on {name}")
            self.assertEqual(ROOT / pins[name]["path"], directory, name)
            self.assertIn(name, gate, f"{name} is missing from the joint package gate")

    def test_selector_file_is_exact_and_matches_the_workflow(self) -> None:
        text = COHORT_FILE.read_text(encoding="utf-8")
        cohort = load_cohort(text)
        selector = "cohort-json: '" + json.dumps(cohort, separators=(",", ":")) + "'"
        workflow = WORKFLOW.read_text(encoding="utf-8")
        self.assertEqual(len(re.findall(r"(?m)^ +cohort-json:", workflow)), 1)
        self.assertIn("      " + selector, workflow.splitlines())
        for bad in ('{"moirai-core":"0.16.0","moirai-core":"0.16.0"}', '["moirai-core"]',
                    '{"moirai-core":"0.16"}', '{"moirai core":"0.16.0"}', '{"moirai-core":null}'):
            with self.subTest(bad=bad), self.assertRaises(AssertionError):
                load_cohort(bad)

    def test_cohort_matches_manifests_lock_requirements_and_package_gate(self) -> None:
        cohort = load_cohort(COHORT_FILE.read_text(encoding="utf-8"))
        self.assert_identities(cohort)
        packages = members()
        publishable = sorted(name for name, (_, p) in packages.items() if p.get("publish") is not False
                             and name in re.findall(r" -p ([A-Za-z0-9_-]+)", WORKFLOW.read_text(encoding="utf-8")))
        stale = publishable[0]
        for damaged in ({**cohort, stale: "0.0.0"},
                        {**cohort, "unregistered-fixture": "1.0.0"},
                        {**cohort, "moirai-python": packages["moirai-python"][1]["version"]}):
            with self.subTest(damaged=damaged), self.assertRaises(AssertionError):
                self.assert_identities(damaged)


if __name__ == "__main__":
    unittest.main()
