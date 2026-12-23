"""Executable contract for Moirai's unarmed Rust release workflow."""

from __future__ import annotations

import io
import os
import re
import subprocess
import sys
import tarfile
import tempfile
import tomllib
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
WORKFLOW = ROOT / ".github" / "workflows" / "rust-release.yml"
ATLAS = "https://github.com/ryancinsight/atlas.git"
COMMAND_TIMEOUT_SECONDS = 60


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
    def test_named_comparison_uses_the_shipped_lock(self) -> None:
        job = yaml_block(WORKFLOW.read_text(encoding="utf-8"), "semver:", 2)
        self.assertIn("baseline-source: locked-registry", job)
        self.assertIn("release-gate: true", job)
        self.assertIn("package: ${{ needs.release-package.outputs.package }}", job)
        self.assertRegex(job, r"semver-gate\.yml@([0-9a-f]{40})[\s\S]*atlas-ref: \1")

    def test_packaged_fixtures_match_the_workspace(self) -> None:
        common = ("localhost-cert.pem", "localhost-key.pem", "README.md")
        for crate in ("moirai-crypto", "moirai-tls", "moirai-http"):
            files = common
            if crate == "moirai-tls":
                files += ("expired-cert.pem", "expired-key.pem")
            for name in files:
                with self.subTest(crate=crate, name=name):
                    path = Path("tests/fixtures") / name
                    self.assertEqual((ROOT / path).read_bytes(), (ROOT / crate / path).read_bytes())

    def test_archives_preserve_executor_dependencies(self) -> None:
        workspace = tomllib.loads((ROOT / "Cargo.toml").read_text())["workspace"]
        for crate in ("moirai-tls", "moirai-http"):
            dependencies = tomllib.loads((ROOT / crate / "Cargo.toml").read_text())["dev-dependencies"]
            self.assertTrue(dependencies["moirai-executor"]["workspace"])
            for name, dep in dependencies.items():
                if isinstance(dep, dict) and dep.get("workspace"):
                    dep = workspace["dependencies"][name]
                if isinstance(dep, dict) and "path" in dep:
                    self.assertIn("version", dep, f"{crate} drops {name} during packaging")

    def test_crypto_release_feature_closures(self) -> None:
        manifest = tomllib.loads((ROOT / "moirai-crypto/Cargo.toml").read_text())
        for provider in (True, False):
            with self.subTest(provider=provider):
                command = ["cargo", "tree", "--locked", "-p", "moirai-crypto",
                           "-e", "normal", "--prefix", "none"]
                if not provider:
                    command.append("--no-default-features")
                result = run(command, cwd=ROOT)
                self.assertEqual(result.returncode, 0, result.stderr)
                packages = {line.split()[0] for line in result.stdout.splitlines() if line}
                for name in ("x25519-dalek", "curve25519-dalek", "rustls"):
                    self.assertEqual(name in packages, provider, name)
                self.assertTrue({"hmac", "sha2"} <= packages)
                self.assertFalse({"ring", "aws-lc-rs", "ed25519-dalek"} & packages)
        # The transitive lower bound in x25519-dalek alone admits 5.0.
        self.assertEqual(manifest["dependencies"]["curve25519-dalek"]["version"], "5.1")

    def test_pending_publisher_receives_only_the_empty_cohort(self) -> None:
        text = WORKFLOW.read_text(encoding="utf-8")
        pending = yaml_block(text, "publish-pending:", 2)
        self.assertIn(
            "uses: ryancinsight/atlas/.github/workflows/crates-publish-pending.yml@",
            pending,
        )
        self.assertRegex(pending, r"(?m)^      cohort-json: '\{\}'$")
        self.assertEqual(text.count("cohort-json: '{}'"), 1)

        manual = yaml_block(text, "publish:", 2)
        self.assertIn("github.event_name == 'workflow_dispatch'", manual)
        self.assertIn("startsWith(github.event.release.tag_name, 'crate-')", manual)
        self.assertNotIn("cohort-json", manual)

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

            # This bare repository is deleted on return. No background
            # maintenance may write into it during TemporaryDirectory cleanup.
            fetch = [
                "git", "-C", str(provider), "fetch", "--no-auto-maintenance",
                "--depth=1", "--no-tags", ATLAS,
            ]
            fetched = run(
                [*fetch, caller_pin.group(1)],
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
                [*fetch, action_pin.group(1)],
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


if __name__ == "__main__":
    unittest.main()
