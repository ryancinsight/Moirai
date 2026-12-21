#!/usr/bin/env python3
"""Matched stock-controller experiments under each policy's pair deadline.

BBR, the default, keeps the original 60 s everywhere. CUBIC and NewReno keep it
everywhere except the one loss-limited case, where ADR 0095 holds them to their
measured limit (quic_profiles.LOSS_LIMITED_DEADLINE_SECONDS).

Each matrix shard is one of the three original repetitions. Together they
retain every one of the 108 original pairs per policy. Fairness supplements
that matrix with two maximum-load pairs sharing the same kernel queues.
"""

import argparse
import concurrent.futures
import contextlib
import dataclasses
import hashlib
import json
import os
from pathlib import Path
import platform
import re
import threading
import time

from quic_profiles import (FRAME_BYTES, MESSAGES, PAIR_DEADLINE_SECONDS, POLICIES, PROFILES,
                           REPETITIONS, SEED, STREAMS, Network, deadline_inventory, execute,
                           pair, pair_deadline)


def competitors(policies):
    """ADR 0079's competing pairs, spelled with one policy inventory's labels."""
    cubic, newreno, bbr = policies
    return ((cubic, cubic), (newreno, cubic), (newreno, newreno), (bbr, cubic), (bbr, bbr))


COMPETITORS = competitors(POLICIES)
# A fairness flow never waits past the slowest competing flow's own deadline.
COLLECTION_GRACE_SECONDS = 10


class QueueSamples:
    """One observer per experiment, identical across policies, including errors."""

    def __init__(self, network):
        self.network = network
        self.stop = threading.Event()
        self.samples = []
        self.error = None
        self.thread = threading.Thread(target=self.observe, daemon=True)

    def observe(self):
        try:
            while not self.stop.is_set():
                self.samples.append({"observed_unix_ns": time.time_ns(),
                                     "counters": self.network.counters()})
                self.stop.wait(1)
        except Exception as error:
            self.error = f"{type(error).__name__}: {error}"

    def __enter__(self):
        self.thread.start()
        return self

    def __exit__(self, *_):
        self.stop.set()
        self.thread.join(timeout=60)
        if self.thread.is_alive():
            raise RuntimeError("queue observer exceeds its bounded shutdown")
        if self.error:
            raise RuntimeError(self.error)


def failure_record(error):
    result = {"error": f"{type(error).__name__}: {error}"}
    for field in ("server_stdout", "server_stderr", "stdout", "stderr"):
        value = getattr(error, field, None)
        result[field] = value.decode(errors="replace") if isinstance(value, bytes) else value
    return result


def last_progress(trace):
    """The last verified-progress line's elapsed seconds and message count."""
    for line in reversed((trace or "").splitlines()):
        if "verified progress and recovery snapshot" not in line:
            continue
        elapsed = re.search(r"\bexchange_elapsed_ns=(\d+)", line)
        messages = re.search(r"\bcompleted_messages=(\d+)", line)
        if elapsed and messages:
            return int(elapsed[1]) / 1e9, int(messages[1])
    return None


def flow_summary(flow):
    """One console clause per flow, so a CI log shows why a pair failed."""
    head = f"{flow['policy']}/{flow['pair_deadline_seconds']}s"
    if "error" not in flow:
        return f"{head} ok in {flow['reports']['client']['exchange_ns'] / 1e9:.1f}s"
    error = flow["error"].splitlines()[0][:160] if flow["error"] else "error"
    reached = last_progress(flow.get("stderr"))
    if reached is None:
        return f"{head} failed with no verified progress: {error}"
    return f"{head} failed after {reached[0]:.1f}s at {reached[1]} messages: {error}"


def record_pair(binary, network, profile, streams, size, policy, *, competing=False, **options):
    deadline = pair_deadline(profile.name, streams, size, policy, competing=competing)
    flow = {"policy": policy, "pair_deadline_seconds": deadline}
    try:
        flow["reports"] = pair(binary, network, streams, size, policy=policy,
                               deadline_seconds=deadline, **options)
    except Exception as error:
        flow.update(failure_record(error))
    return flow


def matrix_cases(repetition):
    policies = POLICIES[repetition:] + POLICIES[:repetition]
    for profile in PROFILES:
        for streams in STREAMS:
            for size in FRAME_BYTES:
                for policy in policies:
                    yield profile, streams, size, policy


def matrix(binary, network, repetition):
    for profile, streams, size, policy in matrix_cases(repetition):
        network.shape(profile)
        record = {"profile": dataclasses.asdict(profile), "streams": streams,
                  "bytes": size, "repetition": repetition,
                  "before": network.counters()}
        with QueueSamples(network) as queues:
            record.update(record_pair(binary, network, profile, streams, size, policy,
                                      cleanup_namespace=False))
        # Join the observer before namespace-wide process cleanup. Its short
        # kernel counter readers are not transport processes to terminate.
        network.stop(0)
        network.stop(1)
        record["queue_samples"] = queues.samples
        record["after"] = network.counters()
        yield record


def fairness(binary, network, repetition):
    rotation = COMPETITORS[repetition:] + COMPETITORS[:repetition]
    for profile in (PROFILES[1], PROFILES[3]):
        for policies in rotation:
            network.shape(profile)
            record = {"profile": dataclasses.asdict(profile), "streams": 16,
                      "bytes": 65_560, "repetition": repetition,
                      "before": network.counters()}
            barrier = threading.Barrier(2)
            with QueueSamples(network) as queues:
                with concurrent.futures.ThreadPoolExecutor(max_workers=2) as workers:
                    tasks = [workers.submit(record_pair, binary, network, profile, 16, 65_560,
                                             policy, competing=True,
                                             address=f"192.0.2.2:{4433 + index}",
                                             barrier=barrier, cleanup_namespace=False)
                             for index, policy in enumerate(policies)]
                    collection = COLLECTION_GRACE_SECONDS + max(
                        pair_deadline(profile.name, 16, 65_560, policy, competing=True)
                        for policy in policies)
                    record["flows"] = [task.result(timeout=collection) for task in tasks]
            network.stop(0)
            network.stop(1)
            record["queue_samples"] = queues.samples
            record["after"] = network.counters()
            yield record


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--binary", type=Path, required=True)
    parser.add_argument("--tc", required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--suite", choices=["matrix", "fairness"], required=True)
    parser.add_argument("--repetition", type=int, choices=range(REPETITIONS), required=True)
    arguments = parser.parse_args()
    network = Network(True, arguments.tc)
    report = {"schema": 1, "status": "running", "suite": arguments.suite,
              "runner": platform.platform(), "revision": execute(["git", "rev-parse", "HEAD"]).strip(),
              "tree": execute(["git", "rev-parse", "HEAD^{tree}"]).strip(),
              "dirty": bool(execute(["git", "status", "--porcelain"])),
              "rustc": execute(["rustc", "-Vv"]), "seed": SEED,
              "iproute2": execute([network.tc, "-V"]), "repetition": arguments.repetition,
              "binary_sha256": hashlib.sha256(arguments.binary.read_bytes()).hexdigest(),
              "lock_sha256": hashlib.sha256(Path("Cargo.lock").read_bytes()).hexdigest(),
              "policies": POLICIES, "messages_per_stream": MESSAGES,
              "pair_deadline_seconds": PAIR_DEADLINE_SECONDS, "operation_deadline_seconds": 5,
              "pair_deadlines": deadline_inventory(),
              "recovery_trace": os.environ.get("MOIRAI_QUIC_RECOVERY_TRACE") == "1",
              "runs": []}
    arguments.output.parent.mkdir(parents=True, exist_ok=True)
    if path := os.environ.get("MOIRAI_QUIC_ENGINE_OBSERVATION"):
        from quic_observation.prepare import verify_provenance
        report["engine_observation"] = json.loads(Path(path).read_text())
        verify_provenance(report["engine_observation"], Path(__file__).resolve().parents[1])
        if report["engine_observation"]["canonical_lock_sha256"] != report["lock_sha256"]:
            raise ValueError("diagnostic build canonical lock differs")

    def save():
        arguments.output.write_text(json.dumps(report, indent=2) + "\n")

    save()
    try:
        with contextlib.ExitStack() as cleanup:
            cleanup.callback(network.close)
            network.setup()
            if report["recovery_trace"]:
                # An extra real original-domain pair proves both child probes
                # capture events before the complete acceptance inventory starts.
                # Every later case resets its original qdisc/seed independently.
                from quic_trace_audit import protocol_trace
                network.shape(PROFILES[0])
                preflight = record_pair(arguments.binary.resolve(strict=True), network,
                                        PROFILES[0], STREAMS[0], FRAME_BYTES[0], POLICIES[0])
                report["trace_preflight"] = preflight
                save()
                if "error" in preflight:
                    raise RuntimeError("authenticated trace preflight fails")
                for role in ("client", "server"):
                    protocol_trace(preflight["reports"]["diagnostics"][f"{role}_stderr"], True)
                    if "engine_observation" in report:
                        from quic_observation.audit import state_trace
                        state_trace(preflight["reports"]["diagnostics"][f"{role}_stderr"])
            experiment = matrix if arguments.suite == "matrix" else fairness
            for record in experiment(arguments.binary.resolve(strict=True), network, arguments.repetition):
                report["runs"].append(record)
                save()
                failed = "error" in record or any("error" in flow for flow in record.get("flows", []))
                summary = "; ".join(flow_summary(flow) for flow in record.get("flows", [record]))
                print(arguments.suite, record["profile"]["name"], record.get("policy", "competing"),
                      record["streams"], record["bytes"], "failed" if failed else "verified",
                      f"[{summary}]", flush=True)
            expected = 108 if arguments.suite == "matrix" else 10
            if len(report["runs"]) != expected:
                raise RuntimeError("experiment inventory is incomplete")
            failures = sum("error" in flow for record in report["runs"]
                           for flow in record.get("flows", [record]))
            report["failed_pairs"] = failures
            if failures:
                raise RuntimeError(f"{failures} process pairs fail; all experiment records remain failures")
    except Exception as error:
        report["status"] = "failed"
        report["error"] = f"{type(error).__name__}: {error}"
        raise
    else:
        report["status"] = "passed"
    finally:
        save()


if __name__ == "__main__":
    main()
