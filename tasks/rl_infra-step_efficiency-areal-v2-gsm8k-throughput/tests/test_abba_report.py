import copy
import unittest

from analyze_abba import SHAS, SERVER60_HTTP_SHA256, summarize


class ReportTests(unittest.TestCase):
    def setUp(self):
        self.records = []
        for index, arm in enumerate(['base', 'head', 'head', 'base']):
            ledger = dict(index=index, arm=arm, commit=SHAS[arm],
                          returncode=0, fresh_controller=True, window=128, drain=16,
                          explicit_warmup_groups=2, measured_groups=2)
            phases = [dict(phase=phase, input_sha256=phase, groups_expected=2,
                           groups_submitted=2, groups_completed=2,
                           groups_rejected=0, samples_expected=16,
                           seconds=20 if arm == 'base' else 10)
                      for phase in ['warmup', 'measured']]
            audit = dict(coverage_pass=True, expected=16, actual=16,
                         reward_covered=16, output_tokens=160, missing=0,
                         duplicates=0, unexpected=0, invalid_token_records=0,
                         empty_outputs=0)
            self.records.append((ledger, phases, audit, copy.deepcopy(audit)))

    def test_complete_block(self):
        report = summarize(self.records)
        self.assertEqual(report['blocks'][0]['base_over_head'], 2)
        self.assertIsNone(report['performance_threshold'])
        self.assertFalse(report['calibrated'])
        self.assertEqual(report['output_token_scope'], 'exported_loss_mask_one_tokens')
        self.assertFalse(report['backend_generated_tokens_verified'])

    def adapted_pair(self):
        records = copy.deepcopy(self.records[:2])
        for ledger, phases, measured_audit, warmup_audit in records:
            ledger.update(index=0, common_server_keepalive_seconds=60,
                          adapted_http_file_sha256=SERVER60_HTTP_SHA256,
                          explicit_warmup_groups=128, measured_groups=1319)
            for phase, audit, groups in [(phases[0], warmup_audit, 128),
                                         (phases[1], measured_audit, 1319)]:
                phase.update(groups_expected=groups, groups_submitted=groups,
                             groups_completed=groups, samples_expected=groups*8)
                audit.update(expected=groups*8, actual=groups*8, reward_covered=groups*8)
        return records

    def test_adapted_pair_is_explicitly_unscored(self):
        report = summarize(self.adapted_pair(), adapted_pair=True)
        for field in ('abba', 'pristine_pr2055', 'calibrated', 'trusted_verifier'):
            self.assertFalse(report[field])
        self.assertEqual(len(report['arms']), 2)
        self.assertEqual(report['arms'][1]['samples'], 10552)
        self.assertEqual(report['base_over_head'], 2)
        self.assertIsNone(report['performance_threshold'])

    def test_pair_requires_exact_shared_source_adaptation(self):
        for field, value in [('adapted_http_file_sha256', 'wrong'),
                             ('common_server_keepalive_seconds', None)]:
            records = self.adapted_pair()
            records[1][0][field] = value
            with self.assertRaises(ValueError):
                summarize(records, adapted_pair=True)

    def test_pair_cannot_drop_work_or_accept_partial_warmup(self):
        for phase in (2, 3):
            records = self.adapted_pair()
            records[0][phase]['actual'] -= 1
            with self.assertRaises(ValueError):
                summarize(records, adapted_pair=True)

    def test_pair_requires_fixed_full_split(self):
        records = self.adapted_pair()
        records[0][0]['measured_groups'] = 256
        with self.assertRaises(ValueError):
            summarize(records, adapted_pair=True)

    def test_pair_rejects_wrong_order_and_extra_arms(self):
        records = self.adapted_pair()
        for invalid in (records[::-1], records + records, records[:1]):
            with self.assertRaises(ValueError):
                summarize(invalid, adapted_pair=True)

    def test_truncated_block(self):
        with self.assertRaises(ValueError):
            summarize(self.records[:-1])

    def test_single_head_is_not_abba(self):
        with self.assertRaises(ValueError):
            summarize([self.records[1]])

    def test_instrumented_arm_is_not_calibration(self):
        self.records[0][0]['connection_instrumentation'] = True
        with self.assertRaises(ValueError):
            summarize(self.records)

    def test_common_adaptation_not_mislabeled_pristine(self):
        for ledger, _, _, _ in self.records:
            ledger['common_server_keepalive_seconds'] = 60
        with self.assertRaises(ValueError):
            summarize(self.records)

    def test_all_arms_cannot_reduce_samples_consistently(self):
        for _, phases, audit, warmup_audit in self.records:
            for phase in phases:
                phase['samples_expected'] = 14
            for report in (audit, warmup_audit):
                for key in ('expected', 'actual', 'reward_covered'):
                    report[key] = 14
        with self.assertRaises(ValueError):
            summarize(self.records)

    def test_boolean_is_not_a_group_count(self):
        self.records[0][1][0]['groups_rejected'] = False
        with self.assertRaises(ValueError):
            summarize(self.records)

    def test_bad_identity(self):
        self.records[1][1][1]['input_sha256'] = 'changed'
        with self.assertRaises(ValueError):
            summarize(self.records)

    def test_missing_samples_despite_pass_flag(self):
        self.records[1][2]['actual'] = 15
        with self.assertRaises(ValueError):
            summarize(self.records)

    def test_invalid_timing(self):
        for value in [float('nan'), float('inf'), -1, 0]:
            records = copy.deepcopy(self.records)
            records[0][1][1]['seconds'] = value
            with self.assertRaises(ValueError):
                summarize(records)

    def test_wrong_order(self):
        self.records[2][0]['arm'] = 'base'
        with self.assertRaises(ValueError):
            summarize(self.records)

    def test_partial_warmup_invalidates_comparison(self):
        self.records[1][3]['missing'] = 1
        with self.assertRaises(ValueError):
            summarize(self.records)

    def test_different_window_or_drain_invalidates_comparison(self):
        for field in ['window', 'drain']:
            with self.subTest(field=field):
                records = copy.deepcopy(self.records)
                records[1][0][field] += 1
                with self.assertRaises(ValueError):
                    summarize(records)

    def test_measurement_cannot_shrink_declared_work(self):
        self.records[0][0]['measured_groups'] += 1
        with self.assertRaises(ValueError):
            summarize(self.records)


if __name__ == '__main__':
    unittest.main()
