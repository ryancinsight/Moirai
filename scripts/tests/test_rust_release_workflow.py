"""Executable contract for Moirai's scoped Rust release workflow."""

from __future__ import annotations

import io
import json
import os
import re
import subprocess
import sys
import tarfile
import tempfile
import textwrap
import tomllib
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
WORKFLOW = ROOT / ".github" / "workflows" / "rust-release.yml"
ATLAS = "https://github.com/ryancinsight/atlas.git"
COMMAND_TIMEOUT_SECONDS = 60
TRANSPORT_COHORT = {"moirai-tls": "0.15.0", "moirai-http": "0.15.0", "moirai-quic": "0.13.0"}


def yaml_block(text: str, heading: str, indent: int) -> str:
    """Return one indentation-delimited YAML mapping entry."""
    lines = text.splitlines()
    marker = f"{' ' * indent}{heading}"
    start = lines.index(marker)
    end = len(lines)
    for index in range(start + 1, len(lines)):
        line = lines[index]
        stripped = line.lstrip()
        indentation = len(line) - len(stripped)
        if stripped and not stripped.startswith("#") and indentation <= indent:
            end = index
            break
    # Comments and blank lines just before the next entry introduce that
    # entry, not this one.
    while end > start + 1 and (
        not lines[end - 1].strip() or lines[end - 1].lstrip().startswith("#")
    ):
        end -= 1
    return "\n".join(lines[start:end])


def run(
    command: list[str],
    *,
    cwd: Path,
    env: dict[str, str] | None = None,
) -> subprocess.CompletedProcess[str]:
    """Run one bounded command and retain complete diagnostics."""
    return subprocess.run(
        command,
        cwd=cwd,
        env=env,
        capture_output=True,
        text=True,
        timeout=COMMAND_TIMEOUT_SECONDS,
        check=False,
    )


class RustReleaseWorkflowTests(unittest.TestCase):
    def assert_transport_scope(self, text: str) -> None:
        pending = yaml_block(text, "publish-pending:", 2)
        self.assertIn(
            "uses: ryancinsight/atlas/.github/workflows/crates-publish-pending.yml@",
            pending,
        )
        selector = json.dumps(TRANSPORT_COHORT, separators=(",", ":"))
        self.assertIn(f"      cohort-json: '{selector}'", pending.splitlines())
        self.assertEqual(len(re.findall(r"(?m)^ +cohort-json:", text)), 1)
        manual = yaml_block(text, "publish:", 2)
        self.assertIn("github.event_name == 'workflow_dispatch'", manual)
        self.assertIn("startsWith(github.event.release.tag_name, 'crate-')", manual)
        self.assertNotIn("cohort-json", manual)

    def test_pending_publisher_receives_only_transport_cohort(self) -> None:
        text = WORKFLOW.read_text(encoding="utf-8")
        self.assert_transport_scope(text)
        for damaged in (
            text.replace('"moirai-tls":"0.15.0",', ""),
            text.replace('"moirai-http":"0.15.0"', '"moirai-http":"0.14.1"'),
            text.replace('"moirai-quic":"0.13.0"', '"moirai-quic":"0.13.0","moirai-runtime":"0.14.0"'),
            re.sub(r"(?m)^ +cohort-json: .*\n", "", text),
        ):
            with self.assertRaises(AssertionError):
                self.assert_transport_scope(damaged)
        workspace = tomllib.loads((ROOT / "Cargo.toml").read_text(encoding="utf-8"))["workspace"]
        lock = tomllib.loads((ROOT / "Cargo.lock").read_text(encoding="utf-8"))
        local = {p["name"]: p["version"] for p in lock["package"] if "source" not in p}
        for name, version in TRANSPORT_COHORT.items():
            manifest = tomllib.loads((ROOT / name / "Cargo.toml").read_text(encoding="utf-8"))
            self.assertEqual((manifest["package"]["name"], manifest["package"]["version"]), (name, version))
            self.assertEqual(local[name], version)
            self.assertEqual(workspace["dependencies"][name]["version"], version)
            self.assertIsNot(manifest["package"].get("publish"), False)
        # The publish command owns dependency ordering: HTTP's manifest makes
        # TLS a prerequisite, rather than relying on JSON insertion order.
        http = tomllib.loads((ROOT / "moirai-http" / "Cargo.toml").read_text(encoding="utf-8"))
        self.assertEqual(http["dependencies"]["moirai-tls"], {"workspace": True})
        for provider, version in {"moirai-core": "0.15.1", "moirai-async": "0.15.1",
                                  "moirai-pal": "0.15.1", "moirai-executor": "0.15.1",
                                  "moirai-crypto": "0.13.0"}.items():
            self.assertEqual(workspace["dependencies"][provider]["version"], version)
            self.assertEqual(local[provider], version)
            self.assertNotIn(provider, TRANSPORT_COHORT)

    def assert_transport_qualification(self, release: str, native: str) -> None:
        paths = yaml_block(release, "pull_request:", 2)
        for path in ("Cargo.toml", "Cargo.lock", "**/Cargo.toml", "**/Cargo.lock"):
            self.assertIn(f"      - '{path}'", paths.splitlines())
        package_gate = yaml_block(release, "verify-packages:", 2)
        self.assertIn("cargo package --locked --registry crates-io", package_gate)
        self.assertNotIn("--no-verify", package_gate)
        selected = {"moirai-http", "moirai-tls", "moirai-quic"}
        self.assertLessEqual(selected, set(re.findall(r" -p ([A-Za-z0-9_-]+)", package_gate)))
        native_gate = yaml_block(native, "native:", 2)
        self.assertIn("runner: [ubuntu-24.04, macos-15, windows-latest]", native_gate)
        for command in ("cargo clippy --locked", "cargo nextest run --locked"):
            lines = [line for line in native_gate.splitlines() if command in line]
            self.assertTrue(any(selected <= set(re.findall(r" -p ([A-Za-z0-9_-]+)", line)) for line in lines))
        self.assertNotIn("continue-on-error", native_gate)
        self.assertIn("fail-fast: false", native_gate)
        profiles = yaml_block(native, "profiles:", 2)
        self.assertIn('"unshaped","delay-10ms","delay-50ms","delay-10ms-loss-1pct"', profiles)

    def test_transport_package_and_native_qualification(self) -> None:
        release = WORKFLOW.read_text(encoding="utf-8")
        native = (WORKFLOW.parent / "quic-transport.yml").read_text(encoding="utf-8")
        self.assert_transport_qualification(release, native)
        for bad in (
            release.replace("      - '**/Cargo.toml'\n", ""),
            release.replace("-p moirai-quic", ""),
            release.replace("cargo package --locked", "cargo package --no-verify --locked"),
        ):
            with self.assertRaises(AssertionError):
                self.assert_transport_qualification(bad, native)
        for bad in (
            native.replace("macos-15, ", ""),
            native.replace("-p moirai-tls", ""),
            native.replace('"delay-50ms",', ""),
        ):
            with self.assertRaises(AssertionError):
                self.assert_transport_qualification(release, bad)

    def test_real_pinned_plan_stops_before_metadata_and_registry_access(self) -> None:
        caller_text = WORKFLOW.read_text(encoding="utf-8")
        caller_pin = re.search(
            r"crates-publish-pending\.yml@([0-9a-f]{40})", caller_text
        )
        if caller_pin is None:
            self.fail("pending publisher must use a full Atlas revision")

        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            provider = root / "provider.git"
            initialized = run(["git", "init", "--bare", str(provider)], cwd=root)
            self.assertEqual(initialized.returncode, 0, initialized.stderr)

            # A detached maintenance process can repack the temporary
            # repository during cleanup. Skip it for these short-lived fetches.
            fetched = run(
                [
                    "git", "-C", str(provider), "fetch", "--no-auto-maintenance", "--depth=1",
                    "--no-tags", ATLAS, caller_pin.group(1),
                ],
                cwd=root,
            )
            self.assertEqual(fetched.returncode, 0, fetched.stderr)
            caller_revision = run(
                ["git", "-C", str(provider), "rev-parse", "FETCH_HEAD"], cwd=root
            )
            self.assertEqual(caller_revision.returncode, 0, caller_revision.stderr)
            self.assertEqual(caller_revision.stdout.strip(), caller_pin.group(1))

            shared = run(
                [
                    "git", "-C", str(provider), "show",
                    "FETCH_HEAD:.github/workflows/crates-publish-pending.yml",
                ],
                cwd=root,
            )
            self.assertEqual(shared.returncode, 0, shared.stderr)
            action_pin = re.search(
                r"actions/crates-pending@([0-9a-f]{40})", shared.stdout
            )
            if action_pin is None:
                self.fail("shared workflow must pin the crates-pending action")

            plan = yaml_block(shared.stdout, "plan:", 2)
            semver = yaml_block(shared.stdout, "semver:", 2)
            publish = yaml_block(shared.stdout, "publish:", 2)
            self.assertNotIn("crates-io-auth-action", plan)
            self.assertNotIn("crates-io-auth-action", semver)
            self.assertIn("if: needs.plan.outputs.count != '0'", semver)
            self.assertIn("if: needs.plan.outputs.count != '0'", publish)
            self.assertIn("crates-io-auth-action@", publish)
            self.assertIn("command: publish", publish)
            self.assertIn("command: tag", publish)

            action_fetch = run(
                [
                    "git", "-C", str(provider), "fetch", "--no-auto-maintenance", "--depth=1",
                    "--no-tags", ATLAS, action_pin.group(1),
                ],
                cwd=root,
            )
            self.assertEqual(action_fetch.returncode, 0, action_fetch.stderr)
            action_revision = run(
                ["git", "-C", str(provider), "rev-parse", "FETCH_HEAD"], cwd=root
            )
            self.assertEqual(action_revision.returncode, 0, action_revision.stderr)
            self.assertEqual(action_revision.stdout.strip(), action_pin.group(1))

            # The helper loads Atlas's shared modules from `scripts/` beside
            # the action (`parents[3]` of the helper), as the action download
            # does, so extract both with their repository layout.
            archived = subprocess.run(
                [
                    "git", "-C", str(provider), "archive", "FETCH_HEAD",
                    ".github/actions/crates-pending", "scripts",
                ],
                cwd=root,
                capture_output=True,
                timeout=COMMAND_TIMEOUT_SECONDS,
                check=False,
            )
            self.assertEqual(
                archived.returncode, 0, archived.stderr.decode(errors="replace")
            )
            checkout = root / "atlas"
            with tarfile.open(fileobj=io.BytesIO(archived.stdout)) as archive:
                archive.getmember(".github/actions/crates-pending/crates_pending.py")
                archive.extractall(checkout, filter="data")
            helper = checkout / ".github" / "actions" / "crates-pending" / "crates_pending.py"

            workspace = root / "empty-workspace"
            workspace.mkdir()
            output = root / "github-output"
            environment = os.environ.copy()
            environment["GITHUB_OUTPUT"] = str(output)
            planned = run(
                [
                    sys.executable, str(helper), "plan", "--owner", "ryancinsight",
                    "--cohort-json", "{}",
                ],
                cwd=workspace,
                env=environment,
            )
            self.assertEqual(planned.returncode, 0, planned.stderr)
            self.assertEqual(planned.stdout, "")
            self.assertEqual(output.read_text(encoding="utf-8"), "count=0\n")
            self.assertEqual(list(workspace.iterdir()), [])

            # Exercise the real pinned scope parser on manifest-derived local
            # package identities, without registry/Cargo access or fake checksums.
            scope_control = run(
                [sys.executable, "-c", textwrap.dedent("""\
                    import json, pathlib, runpy, sys, tomllib
                    api = runpy.run_path(sys.argv[1])
                    root = pathlib.Path(sys.argv[2])
                    expected = json.loads(sys.argv[3])
                    parse, select = api['parse_cohort'], api['cohort_packages']
                    ws = tomllib.loads((root / 'Cargo.toml').read_text())['workspace']
                    packages = []
                    for relative in ws['members']:
                        p = tomllib.loads((root / relative / 'Cargo.toml').read_text())['package']
                        version = p['version']
                        if isinstance(version, dict):
                            version = ws['package']['version']
                        policy = p.get('publish')
                        packages.append({'name': p['name'], 'version': version,
                                         'publish': [] if policy is False else policy})
                    cohort = parse(json.dumps(expected))
                    assert {p['name']: p['version'] for p in select(packages, cohort)} == expected
                    assert select(packages, {}) == []
                    assert select(packages, cohort, names=['moirai-tls'])
                    for bad in [lambda: parse('{"moirai-tls":"0.15.0","moirai-tls":"0.15.0"}'),
                                lambda: select(packages, {**cohort, 'foreign': '1.0.0'}),
                                lambda: select(packages, {**cohort, 'moirai-tls': '0.14.1'}),
                                lambda: select(packages, cohort, names=['moirai-runtime']),
                                lambda: select(packages, cohort, names=['moirai-tls', 'moirai-tls'])]:
                        try:
                            bad()
                        except SystemExit:
                            pass
                        else:
                            raise AssertionError('unsafe scope was accepted')
                    """), str(helper), str(ROOT), json.dumps(TRANSPORT_COHORT)],
                cwd=workspace,
            )
            self.assertEqual(scope_control.returncode, 0, scope_control.stderr)

            # Metrics 0.14.1's breaking notes must not classify Sync 0.14.1.
            # Keep the global history and require the nearest package changelog
            # to preserve both compatible acceptance and real-breaking refusal.
            control = run(
                [
                    sys.executable, "-c",
                    "import pathlib, runpy, sys, tempfile; "
                    "root = pathlib.Path(sys.argv[2]); "
                    "guard = runpy.run_path(sys.argv[1])['breaking_in_compatible_bump']; "
                    "name = 'moirai-sync'; version = '0.14.1'; "
                    "package = {'name': name, 'version': version, "
                    "'manifest_path': str(root / name / 'Cargo.toml')}; "
                    "assert guard(package, '0.14.0', str(root)) is None; "
                    "scratch = tempfile.TemporaryDirectory(); red = pathlib.Path(scratch.name); "
                    "(red / name).mkdir(); "
                    "(red / 'CHANGELOG.md').write_bytes((root / 'CHANGELOG.md').read_bytes()); "
                    "package['manifest_path'] = str(red / name / 'Cargo.toml'); "
                    "(red / name / 'CHANGELOG.md').write_text('## 0.14.1\\n### Breaking\\n'); "
                    "assert guard(package, '0.14.0', str(red)) is not None; scratch.cleanup()",
                    str(helper), str(ROOT),
                ],
                cwd=workspace,
            )
            self.assertEqual(control.returncode, 0, control.stderr)


if __name__ == "__main__":
    unittest.main()
