"""Check the scope instructions on the actual messages of scripted grading votes."""

import unittest

from eth_harness.evaluation import GRADING_SCOPE
from test_grouped_grading import parts, vote
from test_majority_grading import FakeClient, case, completion, rubric_scores, scripted_majority, verdict


class GradingScopeTests(unittest.TestCase):
    def assert_scoped_votes(self, client):
        self.assertTrue(GRADING_SCOPE.strip())
        self.assertEqual(len(client.calls), 3)
        for messages, _ in client.calls:
            self.assertEqual(messages[0]["role"], "system")
            self.assertIn(GRADING_SCOPE, messages[0]["content"])

    def test_single_target_votes(self):
        for mode, reply in (("rubric", rubric_scores()), ("solution", verdict())):
            with self.subTest(mode=mode):
                client = FakeClient(reply, reply, reply)
                scripted_majority(client).grade(case(mode))
                self.assert_scoped_votes(client)

    def test_grouped_votes(self):
        reply = completion(vote())
        client = FakeClient(reply, reply, reply)
        scripted_majority(client).grade_group(parts())
        self.assert_scoped_votes(client)
