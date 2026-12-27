"""Analytical inventory and real archived measurement verification."""

import copy
import gzip
import itertools
import json
from pathlib import Path
import sys
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from quic_profiles import (FRAME_BYTES, LOSS_LIMITED_CASE, LOSS_LIMITED_DEADLINE_SECONDS, MESSAGES,
                           PROFILES, REPETITIONS, STREAMS, verify)
from quic_recovery import COMPETITORS, POLICIES, competitors, flow_summary, matrix_cases
from quic_recovery_audit import (ARCHIVED_POLICIES, audit, audit_default, check_flow,
                                 derive_loss_limited_deadlines, fraction, progress,
                                 projected_completion_seconds, queue_evidence, sampled_fairness)
from fractions import Fraction

RECOVERY = Path(__file__).resolve().parents[2] / 'moirai-quic/measurements/recovery'


def archived_comparisons():
    """Every archived Linux comparison shard (matrix and fairness, all sources)."""
    paths = sorted(p for day in ('2026-10-13', '2026-10-14')
                   for suite in ('matrix', 'fairness')
                   for p in (RECOVERY / day).glob(f'*-{suite}-*.json.gz'))
    return [json.loads(gzip.decompress(p.read_bytes())) for p in paths]


class RecoveryContract(unittest.TestCase):
    def test_real_recovery_archives_retain_full_inventory_and_failed_experiments(self):
        directory = Path(__file__).resolve().parents[2] / 'moirai-quic/measurements/recovery/2026-10-13'
        paths = [*directory.glob('3e353caf-matrix-*.json.gz'),
                 *directory.glob('3e353caf-fairness-*.json.gz')]
        evidence = [json.loads(gzip.decompress(p.read_bytes())) for p in paths]
        result = audit(evidence)
        self.assertEqual(result['counts'], {
            'cubic': {'pairs': 108, 'passed': 105, 'failed': 3,
                      'complete_payload_bytes_per_direction': 1_844_797_440},
            'newreno': {'pairs': 108, 'passed': 104, 'failed': 4,
                        'complete_payload_bytes_per_direction': 1_844_785_152},
            'bbr-experimental': {'pairs': 108, 'passed': 107, 'failed': 1,
                                 'complete_payload_bytes_per_direction': 2_247_595_008}})
        self.assertEqual(len(result['matrix']), 324)
        self.assertEqual(len(result['competing']), 30)
        self.assertEqual(sum(f['status'] == 'failed' for r in result['competing'] for f in r['flows']), 21)
        record = next(r for s in evidence for r in s['runs'] if r['profile']['name'] == 'delay-10ms')
        for name, mutate in [
            ('seed', lambda r: r['before'][0]['qdisc'][0]['options'].__setitem__('seed', 1)),
            ('delay', lambda r: r['before'][0]['qdisc'][0]['options']['delay'].__setitem__('delay', 0.05)),
            ('rate', lambda r: r['before'][0]['qdisc'][0]['options']['rate'].__setitem__('rate', 100_000_000)),
            ('payload coverage', lambda r: r['after'][0]['qdisc'][0].__setitem__('bytes', r['before'][0]['qdisc'][0]['bytes']))]:
            corrupted = copy.deepcopy(record)
            mutate(corrupted)
            with self.subTest(name=name), self.assertRaises(ValueError):
                queue_evidence(corrupted)
        evidence[0]['runs'].pop()
        with self.assertRaises(ValueError):
            audit(evidence)

    def test_sampled_fairness_retains_exact_ratio_boundary_ages_and_failed_status(self):
        def trace(counts):
            # Analytical counters at whole-second observations: flow two
            # validates twice as many complete messages as flow one.
            return '\n'.join(
                f'observed_unix_ns={second * 10**9} exchange_elapsed_ns={(second - 1) * 10**9} '
                f'completed_messages={count} completed_cycle_p95_ns=Some(137) '
                'lost_packets=1 congestion_events=1 congestion_window_bytes=12000 '
                'round_trip_ns=20000000 path_mtu=1200 verified progress and recovery snapshot'
                for second, count in enumerate(counts, 1))
        flows = [{'error': 'unchanged deadline', 'stderr': trace([3, 5, 7])},
                 {'error': 'unchanged deadline', 'stderr': trace([6, 10, 14])}]
        evidence = sampled_fairness(flows, 65_560)
        self.assertEqual(evidence['verified_counter_byte_increments'], [262_240, 524_480])
        self.assertEqual(evidence['jain_sampled_progress'], fraction(Fraction(9, 10)))
        self.assertEqual(evidence['boundary_sample_ages'],
                         [{'start_ns': 0, 'end_ns': 0}, {'start_ns': 0, 'end_ns': 0}])
        self.assertEqual([p['completed_messages'] for p in progress(flows[0]['stderr'])], [3, 5, 7])
        self.assertTrue(all('reports' not in flow and 'error' in flow for flow in flows))
        stalled = [{'error': 'deadline', 'stderr': trace([3, 3, 3])} for _ in range(2)]
        self.assertEqual(sampled_fairness(stalled, 65_560)['jain_sampled_progress'], None)
        self.assertIn('unavailable', sampled_fairness([{'error': 'deadline'}, flows[1]], 65_560))
        with self.assertRaisesRegex(ValueError, 'nonmonotonic completed_messages'):
            progress(trace([7, 5, 3]))

    def test_every_policy_retains_the_original_cartesian_domain(self):
        expected = set(itertools.product([p.name for p in PROFILES], STREAMS,
                                         FRAME_BYTES, range(REPETITIONS)))
        actual = {policy: [] for policy in POLICIES}
        for repetition in range(REPETITIONS):
            cases = list(matrix_cases(repetition))
            self.assertEqual([case[3] for case in cases[:3]],
                             list(POLICIES[repetition:] + POLICIES[:repetition]))
            for profile, streams, size, policy in cases:
                actual[policy].append((profile.name, streams, size, repetition))
        for policy, cases in actual.items():
            with self.subTest(policy=policy):
                self.assertEqual(len(cases), 108)
                self.assertEqual(set(cases), expected)
                self.assertEqual(sum(s * MESSAGES * b for _, s, b, _ in cases), 2_247_598_080)

    def test_loss_limited_deadlines_rederive_from_every_archived_comparison(self):
        derived = derive_loss_limited_deadlines(archived_comparisons())
        self.assertEqual({policy: {setting: row['deadline_seconds'] for setting, row in settings.items()}
                          for policy, settings in derived.items()}, LOSS_LIMITED_DEADLINE_SECONDS)
        # The table in quic_profiles.py and ADR 0095 quotes these rounded values.
        summary = {(policy, setting): (row['flows'], round(float(row['slowest_seconds']), 1),
                                       round(float(row['mean_seconds']), 1))
                   for policy, settings in derived.items() for setting, row in settings.items()}
        self.assertEqual(summary, {('cubic', 'solo'): (15, 95.1, 89.3),
                                   ('cubic', 'competing'): (61, 121.3, 96.9),
                                   ('newreno', 'solo'): (15, 148.5, 138.5),
                                   ('newreno', 'competing'): (41, 160.7, 137.8)})

    def test_projection_uses_the_slower_of_average_and_steady_rates(self):
        def flow(points):
            return {'policy': 'cubic', 'error': 'deadline', 'stderr': '\n'.join(
                f'observed_unix_ns={t * 10**9} exchange_elapsed_ns={t * 10**9} '
                f'completed_messages={m} lost_packets=0 congestion_events=0 '
                'congestion_window_bytes=1 round_trip_ns=1 path_mtu=1452 '
                'verified progress and recovery snapshot' for t, m in points)}
        # Fast start, then 10 echoes/s: the steady rate is the slower projection.
        slowing = flow([(0, 0), (10, 400), (30, 700), (60, 1000)])
        self.assertEqual(projected_completion_seconds(slowing, 2048), 60 + Fraction(1048, 10))
        # Slow start, then 20 echoes/s: the average rate is the slower projection.
        quickening = flow([(0, 0), (30, 0), (60, 600)])
        self.assertEqual(projected_completion_seconds(quickening, 2048), Fraction(60 * 2048, 600))
        self.assertIsNone(projected_completion_seconds(flow([(4, 0)]), 2048))
        self.assertIsNone(projected_completion_seconds({'policy': 'cubic', 'error': 'x'}, 2048))
        complete = {'reports': {'client': {'exchange_ns': 14_250_000_000}}}
        self.assertEqual(projected_completion_seconds(complete, 2048), Fraction(57, 4))

    def test_flow_deadlines_bind_current_shards_and_archived_shards_keep_sixty(self):
        evidence = archived_comparisons()
        limited = next(r for s in evidence for r in s['runs'] if 'flows' not in r
                       and (r['profile']['name'], r['streams'], r['bytes']) == LOSS_LIMITED_CASE
                       and r['policy'] == 'cubic')
        bbr = next(r for s in evidence for r in s['runs'] if 'flows' not in r and 'error' not in r
                   and (r['profile']['name'], r['streams'], r['bytes']) == LOSS_LIMITED_CASE
                   and r['policy'] == 'bbr-experimental')
        check_flow(limited, limited, ARCHIVED_POLICIES, current=False)
        check_flow(bbr, bbr, ARCHIVED_POLICIES, current=False)
        with self.assertRaisesRegex(ValueError, 'archived flow records a deadline'):
            check_flow({**limited, 'pair_deadline_seconds': 110}, limited, ARCHIVED_POLICIES, current=False)
        with self.assertRaisesRegex(ValueError, 'unknown policy'):
            check_flow(bbr, bbr, POLICIES)
        for setting, competing in (('solo', False), ('competing', True)):
            seconds = LOSS_LIMITED_DEADLINE_SECONDS['cubic'][setting]
            check_flow({**limited, 'pair_deadline_seconds': seconds}, limited, competing=competing)
            for wrong in (60, seconds + 5, None):
                with self.subTest(setting=setting, wrong=wrong), \
                        self.assertRaisesRegex(ValueError, 'deadline differs'):
                    check_flow({**limited, 'pair_deadline_seconds': wrong}, limited, competing=competing)
        current = copy.deepcopy(bbr)
        current['policy'] = 'bbr'
        for role in ('client', 'server'):
            current['reports'][role]['congestion_policy'] = 'bbr'
        check_flow({**current, 'pair_deadline_seconds': 60}, current)
        with self.assertRaisesRegex(ValueError, 'deadline differs'):
            check_flow({**current, 'pair_deadline_seconds': 110}, current)

    def test_competitors_and_archived_default_gates(self):
        self.assertEqual(COMPETITORS, (('cubic', 'cubic'), ('newreno', 'cubic'), ('newreno', 'newreno'),
                                       ('bbr', 'cubic'), ('bbr', 'bbr')))
        self.assertEqual(competitors(ARCHIVED_POLICIES)[3:], (('bbr-experimental', 'cubic'),
                                                              ('bbr-experimental', 'bbr-experimental')))
        for source in ('140d60cf', '733afc9f'):
            with self.subTest(source=source):
                shard = json.loads(gzip.decompress(
                    (RECOVERY / '2026-10-14' / f'{source}-default-matrix.json.gz').read_bytes()))
                self.assertEqual(audit_default(shard), json.loads(gzip.decompress(
                    (RECOVERY / '2026-10-14' / f'{source}-default-audit.json.gz').read_bytes())))
                relabelled = copy.deepcopy(shard)
                relabelled['congestion_policy'] = 'bbr'
                with self.assertRaisesRegex(ValueError, 'changed original default'):
                    audit_default(relabelled)

    def test_real_archive_rates_percentiles_and_corruption_rejection(self):
        root = Path(__file__).resolve().parents[2]
        archive = root / 'moirai-quic/measurements/controlled/2026-10-13/8168e21f-matrix.json.gz'
        evidence = json.loads(gzip.decompress(archive.read_bytes()))
        successes = [run for run in evidence['runs'] if 'error' not in run]
        self.assertEqual(len(successes), 105)
        self.assertEqual(sum(run['streams'] * MESSAGES * run['bytes'] for run in successes),
                         1_844_797_440)
        for run in successes:
            for role, responder in [('client', False), ('server', True)]:
                report = run['reports'][role]
                verify(report, responder, run['streams'], run['bytes'])
                for field in ['goodput_bits_per_second', 'p50_ns', 'p95_ns',
                              'verified_payload_bytes_per_direction']:
                    corrupted = copy.deepcopy(report)
                    corrupted[field] += 1
                    with self.subTest(role=role, field=field), self.assertRaises(AssertionError):
                        verify(corrupted, responder, run['streams'], run['bytes'])



class ConsoleSummaries(unittest.TestCase):
    def test_flow_summaries_name_policy_deadline_and_outcome(self):
        ok = {"policy": "bbr", "pair_deadline_seconds": 60,
              "reports": {"client": {"exchange_ns": 14_250_000_000}}}
        self.assertEqual(flow_summary(ok), "bbr/60s ok in 14.2s")
        trace = "\n".join([
            "x verified progress and recovery snapshot exchange_elapsed_ns=30000000000 completed_messages=700",
            "x verified progress and recovery snapshot exchange_elapsed_ns=104500000000 completed_messages=1900",
            "unrelated line"])
        late = {"policy": "cubic", "pair_deadline_seconds": 140,
                "error": "TimeoutError: pair exceeded its deadline\ndetail", "stderr": trace}
        self.assertEqual(flow_summary(late),
                         "cubic/140s failed after 104.5s at 1900 messages: TimeoutError: pair exceeded its deadline")
        early = {"policy": "newreno", "pair_deadline_seconds": 185,
                 "error": "RuntimeError: handshake", "stderr": None}
        self.assertEqual(flow_summary(early),
                         "newreno/185s failed with no verified progress: RuntimeError: handshake")

if __name__ == '__main__':
    unittest.main()
