import copy
import unittest

from verify_training_receipt import verify_training


class TrainingReceiptTests(unittest.TestCase):
    def setUp(self):
        self.rows = [dict(step=i, batch_id=f'b{i}', parameters_before=str(i)*64,
                          parameters_after=str(i+1)*64, optimizer_before=str(i+3)*64,
                          optimizer_after=str(i+4)*64, optimizer_step_before=i,
                          optimizer_step_after=i+1, loss=.2, grad_norm=.1,
                          started_at=10.+i*2, finished_at=11.+i*2) for i in range(3)]

    def verify(self, rows):
        return verify_training(rows, expected_updates=3, expected_batch_ids=['b0','b1','b2'])

    def test_valid_chain_not_provenance(self):
        result = self.verify(self.rows)
        self.assertEqual(result['updates'], 3)
        self.assertFalse(result['provenance_verified'])

    def test_skipping_reordering_and_fabrication(self):
        cases = [self.rows[:2], self.rows[::-1]]
        for key, value in [('parameters_after', '0'*64), ('optimizer_after', '3'*64),
                           ('batch_id', 'wrong'), ('optimizer_step_after', 0),
                           ('grad_norm', 0), ('loss', float('nan')),
                           ('finished_at', 9), ('step', False)]:
            rows = copy.deepcopy(self.rows)
            rows[0][key] = value
            cases.append(rows)
        for rows in cases:
            with self.subTest(rows=rows), self.assertRaises(ValueError):
                self.verify(rows)

    def test_unlinked_state_rejected(self):
        self.rows[1]['parameters_before'] = '9'*64
        with self.assertRaises(ValueError):
            self.verify(self.rows)
