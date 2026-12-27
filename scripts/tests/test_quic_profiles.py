"""Per-policy pair deadlines (ADR 0095) and their delivery to both probes."""

import itertools
import json
import os
from pathlib import Path
import stat
import sys
import tempfile
import textwrap
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from quic_profiles import (DEFAULT_POLICY, FRAME_BYTES, LOSS_LIMITED_CASE,
                           LOSS_LIMITED_DEADLINE_SECONDS, PAIR_DEADLINE_SECONDS, POLICIES,
                           PROFILES, STREAMS, Network, deadline_inventory, pair, pair_deadline)

# A stand-in probe: announces readiness as a server and emits a report that
# satisfies verify(), plus the options it received, so the driver's command
# lines are observable without a network or a Rust build. Like the real
# server, it reports only after its client, which the driver starts once it
# has read the readiness line.
FAKE_PROBE = textwrap.dedent('''\
    import json, pathlib, sys, time
    role, address, streams, messages, size, *options = sys.argv[1:]
    streams, messages, size = int(streams), int(messages), int(size)
    done = pathlib.Path(__file__).with_name("client-done")
    if role == "server":
        print(json.dumps({"ready": "127.0.0.1:1"}), flush=True)
        deadline = time.monotonic() + 10
        while not done.exists() and time.monotonic() < deadline:
            time.sleep(0.01)
        done.unlink()
    count = streams * messages
    samples = list(range(1, count + 1))
    exchange = 10**9
    payload = count * size
    print(json.dumps({
        "schema": 1, "responder": role == "server", "congestion_policy": options[0],
        "streams": streams, "messages_per_stream": messages, "frame_bytes": size,
        "verified_payload_bytes_per_direction": payload, "connection_setup_ns": 1,
        "exchange_ns": exchange, "goodput_bits_per_second": payload * 8 * 10**9 // exchange,
        "p50_ns": samples[(50 * count + 99) // 100 - 1],
        "p95_ns": samples[(95 * count + 99) // 100 - 1],
        "samples_ns": samples, "options": options}), flush=True)
    if role == "client":
        done.touch()
''')


class PairDeadlines(unittest.TestCase):
    def test_default_policy_is_bbr_and_keeps_the_original_deadline_everywhere(self):
        self.assertEqual(DEFAULT_POLICY, "bbr")
        self.assertEqual(POLICIES, ("cubic", "newreno", "bbr"))
        self.assertEqual(PAIR_DEADLINE_SECONDS, 60)
        for profile, streams, size, competing in itertools.product(
                PROFILES, STREAMS, FRAME_BYTES, (False, True)):
            with self.subTest(profile=profile.name, streams=streams, size=size, competing=competing):
                self.assertEqual(pair_deadline(profile.name, streams, size, DEFAULT_POLICY,
                                               competing=competing), 60)

    def test_only_the_loss_limited_case_relaxes_and_only_for_loss_based_policies(self):
        relaxed = {}
        for profile, streams, size, policy, competing in itertools.product(
                PROFILES, STREAMS, FRAME_BYTES, POLICIES, (False, True)):
            seconds = pair_deadline(profile.name, streams, size, policy, competing=competing)
            self.assertGreaterEqual(seconds, 60)
            if seconds != 60:
                relaxed[(profile.name, streams, size, policy, competing)] = seconds
        self.assertEqual(LOSS_LIMITED_CASE, ("delay-10ms-loss-1pct", 16, 65560))
        self.assertEqual(relaxed, {
            (*LOSS_LIMITED_CASE, "cubic", False): 110,
            (*LOSS_LIMITED_CASE, "cubic", True): 140,
            (*LOSS_LIMITED_CASE, "newreno", False): 175,
            (*LOSS_LIMITED_CASE, "newreno", True): 185})
        self.assertEqual(LOSS_LIMITED_DEADLINE_SECONDS, {
            "cubic": {"solo": 110, "competing": 140},
            "newreno": {"solo": 175, "competing": 185}})

    def test_recorded_inventory_and_unknown_labels(self):
        inventory = deadline_inventory()
        self.assertEqual(inventory["default_seconds"], 60)
        self.assertEqual([(e["policy"], e["setting"], e["seconds"]) for e in inventory["loss_limited"]],
                         [("cubic", "competing", 140), ("cubic", "solo", 110),
                          ("newreno", "competing", 185), ("newreno", "solo", 175)])
        self.assertTrue(all((e["profile"], e["streams"], e["bytes"]) == LOSS_LIMITED_CASE
                            for e in inventory["loss_limited"]))
        self.assertEqual(json.loads(json.dumps(inventory)), inventory)
        for label in ("bbr-experimental", "CUBIC", ""):
            with self.subTest(label=label), self.assertRaises(ValueError):
                pair_deadline(*LOSS_LIMITED_CASE, label)

    def test_pair_rejects_a_deadline_below_the_original_before_spawning(self):
        for seconds in (59, 0, 60.0, "110"):
            with self.subTest(seconds=seconds), self.assertRaises(ValueError):
                pair(Path("/nonexistent/quic_load"), Network(False), 1, 24, deadline_seconds=seconds)

    def test_both_probes_receive_the_policy_and_the_enforced_deadline(self):
        with tempfile.TemporaryDirectory() as directory:
            probe = Path(directory) / "quic_load"
            probe.write_text(f"#!{sys.executable}\n{FAKE_PROBE}")
            probe.chmod(probe.stat().st_mode | stat.S_IXUSR)
            trace = os.environ.pop("MOIRAI_QUIC_RECOVERY_TRACE", None)
            try:
                defaulted = pair(probe, Network(False), 1, 24)
                bounded = pair(probe, Network(False), 1, 24, policy="cubic", deadline_seconds=110)
            finally:
                if trace is not None:
                    os.environ["MOIRAI_QUIC_RECOVERY_TRACE"] = trace
        for role in ("client", "server"):
            self.assertEqual(defaulted[role]["options"], ["bbr", "60"])
            self.assertEqual(bounded[role]["options"], ["cubic", "110"])


if __name__ == "__main__":
    unittest.main()
