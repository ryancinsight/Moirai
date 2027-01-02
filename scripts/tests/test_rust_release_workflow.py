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
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
WORKFLOW = ROOT / ".github" / "workflows" / "rust-release.yml"
ATLAS = "https://github.com/ryancinsight/atlas.git"
COMMAND_TIMEOUT_SECONDS = 60
# The armed release scope, '{}' at rest; test_rust_release_cohort.py checks it.
COHORT = json.loads(Path(__file__).with_name("rust_release_cohort.json").read_text(encoding="utf-8"))
SELECTOR = "cohort-json: '" + json.dumps(COHORT, separators=(",", ":")) + "'"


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
    def test_package_verification_is_scoped_to_its_pull_request(self) -> None:
        # Preserve the existing serialization keys for every publishing path.
        # Pending runs can displace each other even with cancellation disabled.
        text = WORKFLOW.read_text(encoding="utf-8")
        self.assertEqual(yaml_block(text, "concurrency:", 0).splitlines(), [
            "concurrency:",
            "  group: ${{ github.event_name == 'pull_request' && "
            "format('crates-verify-pr-{0}', github.event.pull_request.number) || "
            "format('crates-release-{0}', github.event.release.tag_name || "
            "inputs.package || github.event_name) }}",
            "  cancel-in-progress: false",
        ])

    def assert_cohort(self, text: str) -> None:
        # This source contract accepts only the canonical release workflow
        # mapping shape, not a subset of YAML key spellings. Otherwise quoted
        # escapes, explicit pairs or a second `with` mapping can override an
        # apparently valid empty selector without matching a key regex.
        lines = text.splitlines()
        # YAML permits any positive indentation width; an odd-width outer
        # map can make the visible canonical job map a nested merge value.
        # Reject alternate indentation before reasoning about fixed levels.
        for line in lines:
            content = line.lstrip()
            if not content or content.startswith("#"):
                continue
            prefix = line[:len(line) - len(content)]
            self.assertTrue(all(char == " " for char in prefix))
            self.assertEqual(len(prefix) % 2, 0, f"noncanonical indentation: {line!r}")
        root_keys = [line for line in lines if line and not line[0].isspace()
                     and not line.startswith("#")]
        self.assertEqual(root_keys, [
            "name: Crates.io Release", "on:", "permissions:", "concurrency:", "jobs:",
        ])
        jobs = lines[lines.index("jobs:") + 1:]
        # An extra nested prefix before the first two-space key is not a
        # canonical jobs mapping, even if every indentation width is even.
        first_job = next((line for line in jobs if line.strip()
                          and not line.lstrip().startswith("#")), "")
        self.assertEqual(first_job, "  verify-packages:")
        job_keys = [line for line in jobs if re.match(r"^  \S", line)
                    and not line.lstrip().startswith("#")]
        self.assertEqual(job_keys, [
            "  verify-packages:", "  release-package:", "  semver:",
            "  publish:", "  publish-pending:",
        ])
        pending = yaml_block(text, "publish-pending:", 2)
        body = pending.splitlines()
        self.assertEqual(len(body), 10)
        self.assertRegex(
            body[2],
            r"^    uses: ryancinsight/atlas/\.github/workflows/crates-publish-pending\.yml@[0-9a-f]{40}$",
        )
        self.assertRegex(body[7], r'^      rust-toolchain: "\d+\.\d+\.\d+"$')
        self.assertEqual(body, [
            "  publish-pending:",
            "    if: github.event_name == 'push' || github.event_name == 'schedule'",
            body[2],
            "    permissions:",
            "      contents: write # release tags for the published versions",
            "      id-token: write # OIDC trusted publishing; no stored registry token.",
            "    with:",
            body[7],
            "      semver-baseline-source: locked-registry",
            "      " + SELECTOR,
        ])
        self.assertEqual(lines[lines.index("  publish-pending:"):], body)

        manual = yaml_block(text, "publish:", 2)
        self.assertIn("github.event_name == 'workflow_dispatch'", manual)
        self.assertIn("startsWith(github.event.release.tag_name, 'crate-')", manual)
        self.assertNotIn("cohort-json", manual)

    def test_pending_publisher_receives_only_the_reviewed_cohort(self) -> None:
        text = WORKFLOW.read_text(encoding="utf-8")
        self.assert_cohort(text)
        pending = yaml_block(text, "publish-pending:", 2)
        uses = next(line.strip() for line in pending.splitlines()
                    if line.strip().startswith("uses: "))
        for damaged in (
            text.replace(SELECTOR, "cohort-json: '" + json.dumps({"moirai-runtime": "0.0.0"}) + "'"),
            text.replace(SELECTOR, "cohort-json: '" + json.dumps({"moirai-quic": "0.0.0"}) + "'"),
            re.sub(r"(?m)^ +cohort-json: .*\n", "", text),
            text + "\n      cohort-json: '{}'\n",
            text + "\n      cohort-json: '" + json.dumps({"moirai-runtime": "0.0.0"}) + "'\n",
            text + "\n      cohort-json : '{}'\n",
            text + "\n      'cohort-json': '{}'\n",
            text + '\n      "cohort-json": {}\n',
            text + '\n      "cohort\\u002djson": \'{"moirai-runtime":"0.0.0"}\'\n',
            text + '\n      ? cohort-json\n      : \'{"moirai-runtime":"0.0.0"}\'\n',
            text + '\n    with: {cohort-json: \'{"moirai-runtime":"0.0.0"}\'}\n',
            text + "\n    'with': {cohort-json: '{}'}\n",
            text + "\n  'publish-pending': {}\n",
            text + '\n? jobs\n: {}\n',
            # A one-space map overrides the explicit pending job through
            # YAML merge semantics; the two-space map then isn't the jobs map.
            text.replace(
                "jobs:\n",
                "jobs:\n publish-pending: {if: \"github.event_name == 'push' || "
                "github.event_name == 'schedule'\", " + uses + ", "
                "permissions: {contents: write, id-token: write}, "
                "with: {rust-toolchain: \"1.97.0\", semver-baseline-source: locked-registry, "
                "cohort-json: '{\"moirai-runtime\":\"0.0.0\"}'}}\n <<:\n",
                1,
            ),
            text.replace("jobs:\n", "jobs:\n x:\n", 1),
            text.replace("jobs:\n", "jobs:\n    x:\n", 1),
            text.replace("jobs:\n", "jobs:\n  <<:\n", 1),
            text.replace("jobs:\n", "jobs:\n\tx:\n", 1),
            text.replace("jobs:\n", "jobs:\n\u00a0x:\n", 1),
        ):
            with self.subTest(damaged=damaged[-120:]), self.assertRaises(AssertionError):
                self.assert_cohort(damaged)

    def assert_transport_qualification(self, release: str, native: str) -> None:
        paths = yaml_block(release, "pull_request:", 2)
        for path in ("Cargo.toml", "Cargo.lock", "**/Cargo.toml", "**/Cargo.lock"):
            self.assertIn(f"      - '{path}'", paths.splitlines())
        package_gate = yaml_block(release, "verify-packages:", 2)
        self.assertIn("cargo package --locked --registry crates-io", package_gate)
        self.assertNotIn("--no-verify", package_gate)
        selected = {"moirai-http", "moirai-tls", "moirai-quic"}
        self.assertLessEqual(selected | {"moirai-runtime"}, set(re.findall(r" -p ([A-Za-z0-9_-]+)", package_gate)))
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
            release.replace("-p moirai-runtime", ""),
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

            # Derive real local identities afresh rather than freeze an old
            # released version. The at-rest selector stays empty; separately
            # prove that the pinned parser admits a deliberate exact scope
            # while rejecting stale, foreign and duplicate scopes.
            scope_control = run(
                [sys.executable, "-c", textwrap.dedent("""\
                    import json, pathlib, runpy, sys, tomllib
                    api = runpy.run_path(sys.argv[1])
                    root = pathlib.Path(sys.argv[2])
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
                    local = {p['name']: p['version'] for p in packages}
                    assert len(local) == len(packages)
                    name, other = 'moirai-runtime', 'moirai-quic'
                    version = local[name]
                    wrong = '0.0.0' if version != '0.0.0' else '0.0.1'
                    expected = {name: version}
                    cohort = parse(json.dumps(expected))
                    assert {p['name']: p['version'] for p in select(packages, cohort)} == expected
                    assert select(packages, cohort, names=[name])
                    assert select(packages, {}) == []
                    entry = json.dumps(name) + ':' + json.dumps(version)
                    assert 'unregistered-fixture' not in local
                    for bad in [lambda: parse('{' + entry + ',' + entry + '}'),
                                lambda: select(packages, {**cohort, 'unregistered-fixture': '1.0.0'}),
                                lambda: select(packages, {name: wrong}),
                                lambda: select(packages, cohort, names=[other]),
                                lambda: select(packages, cohort, names=[name, name])]:
                        try:
                            bad()
                        except SystemExit:
                            pass
                        else:
                            raise AssertionError('unsafe scope was accepted')
                    """), str(helper), str(ROOT)],
                cwd=workspace,
            )
            self.assertEqual(scope_control.returncode, 0, scope_control.stderr)

            # Metrics 0.14.1's breaking notes must not classify the compatible Sync, Utils
            # or GPU 0.14.1: each nearest package changelog keeps acceptance and refusal.
            control = run(
                [
                    sys.executable, "-c",
                    "import pathlib, runpy, sys, tempfile\n"
                    "root = pathlib.Path(sys.argv[2])\n"
                    "guard = runpy.run_path(sys.argv[1])['breaking_in_compatible_bump']\n"
                    "for name in ('moirai-sync', 'moirai-utils', 'moirai-gpu'):\n"
                    "    package = {'name': name, 'version': '0.14.1', 'manifest_path': str(root / name / 'Cargo.toml')}\n"
                    "    assert guard(package, '0.14.0', str(root)) is None, name\n"
                    "    scratch = tempfile.TemporaryDirectory(); red = pathlib.Path(scratch.name)\n"
                    "    (red / name).mkdir(); package['manifest_path'] = str(red / name / 'Cargo.toml')\n"
                    "    (red / 'CHANGELOG.md').write_bytes((root / 'CHANGELOG.md').read_bytes())\n"
                    "    (red / name / 'CHANGELOG.md').write_text('## 0.14.1\\n### Breaking\\n')\n"
                    "    assert guard(package, '0.14.0', str(red)) is not None, name; scratch.cleanup()",
                    str(helper), str(ROOT),
                ],
                cwd=workspace,
            )
            self.assertEqual(control.returncode, 0, control.stderr)


if __name__ == "__main__":
    unittest.main()
