import unittest

from reward_scorer import visible_qwen3_content


class RewardParserTests(unittest.TestCase):
    def test_reasoning_not_an_answer(self):
        self.assertEqual(visible_qwen3_content('<think>42</think>41'), '41')
        self.assertEqual(visible_qwen3_content('<think>42'), '')
        self.assertEqual(visible_qwen3_content('\n<think>42</think>\n 41 '), '41')

    def test_plain_response_preserved(self):
        self.assertEqual(visible_qwen3_content('Answer 42'), 'Answer 42')
        self.assertEqual(visible_qwen3_content('42</think>41'), '42</think>41')
