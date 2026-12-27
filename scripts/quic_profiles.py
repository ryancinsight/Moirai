#!/usr/bin/env python3
"""Measure the ADR 0075 workload using real mutually authenticated processes.

Only task-owned Linux namespaces receive netem rules. The same process/byte/
metrics verifier runs on loopback for native platform evidence. Measurements
are controlled profiles; no TCP comparison or wide-area equivalence is implied.
"""

import argparse
import contextlib
import dataclasses
from fractions import Fraction
import json
import os
from pathlib import Path
import platform
import queue
import subprocess
import sys
import threading
import time
import uuid


@dataclasses.dataclass(frozen=True)
class Profile:
    name: str
    delay_ms: int = 0
    loss: str = "0%"
    rate: str | None = None


PROFILES = [Profile("unshaped"), Profile("delay-10ms", 10, rate="100mbit"),
            Profile("delay-50ms", 50, rate="100mbit"),
            Profile("delay-10ms-loss-1pct", 10, "1%", "100mbit")]
STREAMS = [1, 4, 16]
FRAME_BYTES = [24, 4096, 65560]
MESSAGES = 128
REPETITIONS = 3
SEED = 20261013

# Congestion policies the probe accepts, as its reports label them. BBR is the
# default (ADR 0095): the only stock controller that meets the 60 s pair
# deadline under 1% random loss.
POLICIES = ("cubic", "newreno", "bbr")
DEFAULT_POLICY = "bbr"

# ADR 0075's whole-pair deadline. Every policy keeps it in every case except
# the one loss-limited case below, and the default policy keeps it everywhere.
PAIR_DEADLINE_SECONDS = 60

# MOI-QUIC-RECOVERY-001 (ADR 0095): at 1% netem loss, 16 streams x 128 echoes
# x 65,560 bytes need 2.238 MB/s per direction for 60 s. Loss-based CUBIC and
# NewReno settle near 12-15 datagrams of window there; the analytic and relay
# bound is in moirai-quic/measurements/recovery/2026-12-19/README.md. They are
# held to their measured limit instead of to 60 s, never beyond it:
#
#   deadline = ceil5(1.15 * slowest projected completion)
#
# A projection extends one recorded flow's verified progress at its 60 s
# deadline to all 2048 echoes, by its average rate and by its last-30 s rate,
# and keeps the slower (quic_recovery_audit.projected_completion_seconds).
# "Slowest" is over every loss-based flow of this case in the archived Linux
# comparisons (2026-10-13 and 2026-10-14, six sources). The 15% margin is
# about twice the slowest solo flow's excess over the solo mean (6.5% CUBIC,
# 7.2% NewReno). A competing pair shares the kernel queues with a second flow,
# which slows the loss-based flow further, so it has its own bound:
#
#   policy   setting    flows  slowest   mean   deadline
#   cubic    solo          15   95.1 s   89.3 s   110 s
#   cubic    competing     61  121.3 s   96.9 s   140 s   (slowest beside BBR)
#   newreno  solo          15  148.5 s  138.5 s   175 s
#   newreno  competing     41  160.7 s  137.8 s   185 s
#
# test_quic_recovery re-derives this table from the archives. The relay's
# GSO-burst echo runs (98 s CUBIC, 145 s NewReno) fall inside it; per-datagram
# loss (about 223 s / 336 s) does not, so a change in loss granularity, such as
# disabling UDP GSO, requires a new derivation rather than a larger deadline.
LOSS_LIMITED_CASE = ("delay-10ms-loss-1pct", 16, 65560)
LOSS_LIMITED_DEADLINE_SECONDS = {
    "cubic": {"solo": 110, "competing": 140},
    "newreno": {"solo": 175, "competing": 185},
}
DEADLINE_MARGIN = Fraction(115, 100)
DEADLINE_STEP_SECONDS = 5


def pair_deadline(profile, streams, size, policy, *, competing=False):
    """Whole-pair deadline in seconds for one flow of one case."""
    if policy not in POLICIES:
        raise ValueError(f"unknown congestion policy {policy!r}")
    if (profile, streams, size) == LOSS_LIMITED_CASE and policy in LOSS_LIMITED_DEADLINE_SECONDS:
        return LOSS_LIMITED_DEADLINE_SECONDS[policy]["competing" if competing else "solo"]
    return PAIR_DEADLINE_SECONDS


def deadline_inventory():
    """The deadline table as recorded in, and audited from, every report."""
    profile, streams, size = LOSS_LIMITED_CASE
    return {"default_seconds": PAIR_DEADLINE_SECONDS,
            "loss_limited": [{"profile": profile, "streams": streams, "bytes": size,
                              "policy": policy, "setting": setting, "seconds": seconds}
                             for policy, settings in sorted(LOSS_LIMITED_DEADLINE_SECONDS.items())
                             for setting, seconds in sorted(settings.items())]}


def execute(arguments, **options):
    result = subprocess.run(arguments, text=True, capture_output=True,
                            timeout=options.pop("timeout", 60), **options)
    if result.returncode:
        sys.stderr.write(result.stderr)
        result.check_returncode()
    return result.stdout


class Network:
    def __init__(self, shaped, tc="tc"):
        self.shaped = shaped
        self.tc = tc
        self.names = [f"moirai-quic-{uuid.uuid4().hex[:12]}-{role}" for role in ("client", "server")]
        self.created = []
        self.address = "192.0.2.2:4433" if shaped else "127.0.0.1:0"

    def prefix(self, role):
        return ["sudo", "ip", "netns", "exec", self.names[role]] if self.shaped else []

    def probe_prefix(self, role, trace):
        # sudo filters the controller's environment. Forward only this public
        # diagnostic switch inside the owned namespace, without sudo -E.
        environment = ["env", "MOIRAI_QUIC_RECOVERY_TRACE=1"] if self.shaped and trace else []
        return [*self.prefix(role), *environment]

    def setup(self):
        if not self.shaped:
            return
        if platform.system() != "Linux":
            raise RuntimeError("isolated netem profiles require Linux namespace administration")
        for name in self.names:
            execute(["sudo", "ip", "netns", "add", name])
            self.created.append(name)
        execute(["sudo", "ip", "link", "add", "quic-client", "netns", self.names[0],
                 "type", "veth", "peer", "name", "quic-server", "netns", self.names[1]])
        for role, interface, address in [(0, "quic-client", "192.0.2.1/24"),
                                         (1, "quic-server", "192.0.2.2/24")]:
            prefix = self.prefix(role)
            execute([*prefix, "ip", "link", "set", "lo", "up"])
            execute([*prefix, "ip", "address", "add", address, "dev", interface])
            execute([*prefix, "ip", "link", "set", interface, "up"])

    def shape(self, profile):
        if not self.shaped:
            return
        for role, interface in [(0, "quic-client"), (1, "quic-server")]:
            options = ["netem", "seed", str(SEED)]
            if profile.delay_ms:
                options.extend(["delay", f"{profile.delay_ms}ms"])
            if profile.loss != "0%":
                options.extend(["loss", profile.loss])
            if profile.rate:
                options.extend(["rate", profile.rate])
            execute([*self.prefix(role), self.tc, "qdisc", "replace", "dev", interface,
                     "root", *options])

    def counters(self):
        if not self.shaped:
            return None
        counters = []
        for role, interface in [(0, "quic-client"), (1, "quic-server")]:
            prefix = self.prefix(role)
            lines = execute([*prefix, "cat", "/proc/net/snmp"]).splitlines()
            udp = [line.split()[1:] for line in lines if line.startswith("Udp:")]
            if len(udp) != 2 or len(udp[0]) != len(udp[1]):
                raise RuntimeError("namespace UDP counter schema is invalid")
            counters.append({"qdisc": json.loads(execute([*prefix, self.tc, "-s", "-j", "qdisc", "show", "dev", interface])),
                             "udp": dict(zip(udp[0], map(int, udp[1]), strict=True)),
                             "sockets": execute([*prefix, "ss", "-u", "-a", "-n", "-m"])})
        return counters

    def stop(self, role):
        if self.shaped and self.names[role] in self.created:
            processes = execute(["sudo", "ip", "netns", "pids", self.names[role]]).split()
            if any(not value.isdecimal() or int(value) <= 1 for value in processes):
                raise RuntimeError("owned namespace process inventory is invalid")
            if processes:
                result = subprocess.run(["sudo", "kill", "-KILL", *processes],
                                        text=True, capture_output=True, timeout=60)
                if result.returncode:
                    # An inventoried process can exit before kill. Accept that
                    # race only after a fresh kernel inventory proves the owned
                    # namespace is empty; retain real cleanup/permission errors.
                    remaining = execute(["sudo", "ip", "netns", "pids", self.names[role]]).split()
                    if remaining:
                        sys.stderr.write(result.stderr)
                        result.check_returncode()

    def close(self):
        for role in range(len(self.names)):
            self.stop(role)
        for name in reversed(self.created):
            execute(["sudo", "ip", "netns", "delete", name])


def verify(report, responder, streams, size):
    assert report["schema"] == 1 and report["responder"] is responder
    assert report["streams"] == streams and report["messages_per_stream"] == MESSAGES
    assert report["frame_bytes"] == size
    assert report["verified_payload_bytes_per_direction"] == streams * MESSAGES * size
    samples = report["samples_ns"]
    assert len(samples) == streams * MESSAGES and samples == sorted(samples)
    assert all(type(sample) is int and sample >= 0 for sample in samples)
    assert report["exchange_ns"] > 0 and report["connection_setup_ns"] > 0
    assert report["goodput_bits_per_second"] == streams * MESSAGES * size * 8 * 10**9 // report["exchange_ns"]
    for percent in [50, 95]:
        assert report[f"p{percent}_ns"] == samples[(percent * len(samples) + 99) // 100 - 1]


def pair(binary, network, streams, size, *, policy=DEFAULT_POLICY,
         deadline_seconds=PAIR_DEADLINE_SECONDS, address=None, barrier=None,
         cleanup_namespace=True):
    trace = os.environ.get("MOIRAI_QUIC_RECOVERY_TRACE")
    if trace not in (None, "1"):
        raise ValueError("MOIRAI_QUIC_RECOVERY_TRACE must be absent or 1")
    if type(deadline_seconds) is not int or deadline_seconds < PAIR_DEADLINE_SECONDS:
        raise ValueError("a pair deadline is whole seconds and never below the original 60 s")
    deadline = time.monotonic() + deadline_seconds
    # Both probes enforce the same whole-pair deadline the controller does.
    options = [policy, str(deadline_seconds)]
    command = [str(binary), "server", address or network.address, str(streams), str(MESSAGES), str(size), *options]
    server = subprocess.Popen([*network.probe_prefix(1, trace == "1"), *command], text=True,
                              stdout=subprocess.PIPE, stderr=subprocess.PIPE)
    ready = queue.Queue()
    collected = {}

    def collect_server():
        try:
            ready.put(server.stdout.readline())
            # Drain both pipes while the client runs. Diagnostic volume must
            # never impose pipe backpressure on the real transport process.
            collected["stdout"], collected["stderr"] = server.communicate()
        except Exception as error:
            collected["error"] = error

    reader = threading.Thread(target=collect_server, daemon=True)
    reader.start()
    try:
        line = ready.get(timeout=min(5, deadline - time.monotonic()))
        address = json.loads(line)["ready"]
        if barrier is not None:
            barrier.wait(timeout=min(5, deadline - time.monotonic()))
        client = subprocess.run([*network.probe_prefix(0, trace == "1"), str(binary), "client", address,
                                 str(streams), str(MESSAGES), str(size), *options], text=True,
                                capture_output=True, timeout=deadline - time.monotonic())
        client.check_returncode()
        reader.join(timeout=max(0, deadline - time.monotonic()))
        if reader.is_alive():
            raise subprocess.TimeoutExpired(command, deadline_seconds)
        if "error" in collected:
            raise collected["error"]
        stdout, stderr = collected["stdout"], collected["stderr"]
        if server.returncode != 0:
            raise RuntimeError(f"QUIC server fails: {stderr}")
        reports = {"client": json.loads(client.stdout), "server": json.loads(stdout)}
        verify(reports["client"], False, streams, size)
        verify(reports["server"], True, streams, size)
        assert all(report["congestion_policy"] == policy for report in reports.values())
        reports["diagnostics"] = {"client_stderr": client.stderr, "server_stderr": stderr}
        return reports
    finally:
        failure = sys.exception()
        # A shared-queue experiment owns several pairs in these namespaces.
        # The controller drains/kills its namespace only after all pairs finish.
        if failure is not None and server.poll() is None:
            remaining = deadline - time.monotonic()
            if remaining > 0:
                # An early client failure still leaves its peer the original
                # budget to emit the originating failure/drain.
                reader.join(timeout=min(5, remaining))
        if cleanup_namespace:
            network.stop(0)
            network.stop(1)
        if server.poll() is None:
            server.terminate()
            try:
                server.wait(timeout=5)
            except subprocess.TimeoutExpired:
                server.kill()
                server.wait(timeout=5)
        reader.join(timeout=5)
        if reader.is_alive():
            raise RuntimeError("task-owned output reader did not terminate")
        if "error" in collected:
            raise collected["error"]
        if failure is not None:
            failure.server_stdout = collected["stdout"]
            failure.server_stderr = collected["stderr"]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--binary", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--network", choices=["loopback", "netem"], default="loopback")
    parser.add_argument("--tc", default="tc", help="Exact seeded-netem tool selected by the caller")
    parser.add_argument("--policy", choices=POLICIES, default=DEFAULT_POLICY)
    parser.add_argument("--case", default="", help="Diagnostic PROFILE:STREAMS:FRAME_BYTES; default verifies the full matrix")
    arguments = parser.parse_args()
    cases = [(profile, streams, size) for profile in PROFILES if arguments.network == "netem" or profile == PROFILES[0]
             for streams in STREAMS for size in FRAME_BYTES]
    if arguments.case:
        cases = [(profile, streams, size) for profile, streams, size in cases
                 if arguments.case == f"{profile.name}:{streams}:{size}"]
        if len(cases) != 1:
            parser.error("case must identify one member of the declared profile/stream/frame domain")
    network = Network(arguments.network == "netem", arguments.tc)
    report = {"schema": 1, "status": "running", "network": arguments.network, "runner": platform.platform(),
              "revision": execute(["git", "rev-parse", "HEAD"]).strip(),
              "dirty": bool(execute(["git", "status", "--porcelain"])),
              "rustc": execute(["rustc", "-Vv"]), "seed": SEED, "selected_case": arguments.case,
              "expected_pairs": len(cases) * REPETITIONS, "congestion_policy": arguments.policy,
              "pair_deadlines": deadline_inventory(), "runs": []}
    if network.shaped:
        report["iproute2"] = execute([network.tc, "-V"])
    arguments.output.parent.mkdir(parents=True, exist_ok=True)
    arguments.output.write_text(json.dumps(report, indent=2) + "\n")
    try:
        with contextlib.ExitStack() as cleanup:
            cleanup.callback(network.close)
            network.setup()
            for profile, streams, size in cases:
                for repetition in range(REPETITIONS):
                    network.shape(profile)
                    deadline = pair_deadline(profile.name, streams, size, arguments.policy)
                    record = {"profile": dataclasses.asdict(profile), "repetition": repetition,
                              "streams": streams, "bytes": size, "pair_deadline_seconds": deadline,
                              "before": network.counters()}
                    try:
                        record["reports"] = pair(arguments.binary.resolve(strict=True), network, streams, size,
                                                 policy=arguments.policy, deadline_seconds=deadline)
                    except Exception as error:
                        record["error"] = f"{type(error).__name__}: {error}"
                        record["server_stdout"] = getattr(error, "server_stdout", None)
                        record["server_stderr"] = getattr(error, "server_stderr", None)
                        if isinstance(error, (subprocess.CalledProcessError, subprocess.TimeoutExpired)):
                            for field in ["stdout", "stderr"]:
                                value = getattr(error, field)
                                record[f"error_{field}"] = value.decode(errors="replace") if isinstance(value, bytes) else value
                    finally:
                        record["after"] = network.counters()
                        report["runs"].append(record)
                        arguments.output.write_text(json.dumps(report, indent=2) + "\n")
                    print(profile.name, streams, size, repetition, "failed" if "error" in record else "verified", flush=True)
            # Every failure blocks: the default policy keeps 60 s everywhere and
            # the loss-limited bounds already are the measured limit (ADR 0095).
            failures = sum("error" in record for record in report["runs"])
            if failures:
                raise RuntimeError(f"{failures} of {report['expected_pairs']} process pairs fail; complete failure evidence is preserved")
    except Exception as error:
        report["status"] = "failed"
        report["error"] = f"{type(error).__name__}: {error}"
        if isinstance(error, subprocess.CalledProcessError):
            report["error_stdout"] = error.stdout
            report["error_stderr"] = error.stderr
        raise
    else:
        report["status"] = "passed"
    finally:
        arguments.output.write_text(json.dumps(report, indent=2) + "\n")


if __name__ == "__main__":
    main()
