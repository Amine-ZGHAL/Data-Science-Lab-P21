from copy import deepcopy
from types import SimpleNamespace
import unittest

from eth_harness import plan_verify as pv
from eth_harness.storage import HarnessError


class Client:
    model = "synthetic"

    def __init__(self, *replies):
        self.replies = iter(replies)
        self.calls = []

    def complete(self, messages, max_tokens):
        self.calls.append((messages, max_tokens))
        reply = next(self.replies)
        if isinstance(reply, Exception):
            raise reply
        text, reason = reply if isinstance(reply, tuple) else (reply, "stop")
        return SimpleNamespace(content=text, finish_reason=reason, input_tokens=7, output_tokens=3)


class PlanVerifyTests(unittest.TestCase):
    def setUp(self):
        self.history = []
        self.task = [{"type": "text", "text": "Question (a) and (b)"},
                     {"type": "image_url", "image_url": {"url": "synthetic diagram"}}]

    def solve(self, client, **kwargs):
        return pv.solve(client, "Exam instructions.", self.task, None,
                        on_checkpoint=self.history.append, **kwargs)

    def counts(self):
        return pv.summary({"plan_verify": pv.POLICY, "plan_verify_results": {"1": self.history[-1]},
                           "subquestion_plan": {"questions": ["1"]}})["plan_verify_counts"]

    def test_pass_keeps_full_answer_and_preserves_images(self):
        client = Client("check signs", "  (a) yes\n(b) no\n", "**PASS**.")
        self.assertEqual(self.solve(client)["raw_response"], "  (a) yes\n(b) no\n")
        self.assertEqual(len(client.calls), 3)
        for messages, budget in client.calls:
            self.assertIsNone(budget)
            self.assertEqual(messages[1]["content"][:2], self.task)
            self.assertEqual(len(messages), 2)
        self.assertEqual(self.counts()["passed"], 1)
        self.assertEqual([len(c["attempts"]) for c in self.history], [1, 2, 3])
        self.assertEqual(self.solve(Client(), checkpoint=self.history[-1])["status"], "ok")

    def test_all_python_roles_can_finish_without_opening_a_session(self):
        from unittest.mock import Mock
        from eth_harness.python_exam import DEFAULT_SETTINGS, QWEN_SOLVER_MODEL, make_python_exam_client
        client = Client("plan", "answer", "PASS")
        client.model = QWEN_SOLVER_MODEL
        client.complete_stream = client.complete
        tool = Mock()
        result = self.solve(make_python_exam_client(client, tool), python_settings=DEFAULT_SETTINGS)
        self.assertEqual(result["raw_response"], "answer")
        self.assertEqual(len(client.calls), 3)
        tool.session.assert_not_called()
        tool.execute.assert_not_called()
        for messages, _ in client.calls:
            self.assertEqual(messages[1]["content"][:2], self.task)
            self.assertIn("<python>", messages[1]["content"][-1]["text"])
            self.assertNotIn("No tools", messages[0]["content"])
        for request in pv.checkpoint_requests(self.history[-1]):
            self.assertEqual(request["python_metrics"]["counts"]["python_calls"], 0)

    def test_resumed_python_revision_gets_format_feedback_on_its_first_call(self):
        from test_python_solver import Client as PythonClient, Tool
        from eth_harness.python_exam import make_python_exam_client

        settings = {"max_model_calls": 1, "max_python_calls": 1}
        tool = Tool()
        initial = PythonClient("plan", "draft", "1. Check the units.", "<python>print(5)")
        failed = self.solve(make_python_exam_client(initial, tool), python_settings=settings)
        self.assertEqual(failed["python_metrics"]["error_code"], "invalid_tool_request")
        saved = self.history[-1]
        for has_subtype in (False, True):
            with self.subTest(has_subtype=has_subtype):
                parent = deepcopy(saved)
                if not has_subtype:
                    del parent["attempts"][-1]["request"]["python_metrics"]["tool_format_issue"]
                resumed = PythonClient("revised answer", "PASS")
                result = self.solve(make_python_exam_client(resumed, tool), checkpoint=parent, python_settings=settings)
                self.assertEqual(result["raw_response"], "revised answer")
                self.assertEqual(len(resumed.calls), 2)
                revision, verification = (messages for messages, _ in resumed.calls)
                hint = "The previous attempt at this stage returned a malformed Python request."
                self.assertIn(hint, revision[-1]["content"])
                self.assertIn("Check the units", revision[-1]["content"])
                self.assertEqual("no matching closing tag" in revision[-1]["content"], has_subtype)
                self.assertEqual(revision[1]["content"][:2], self.task)
                self.assertNotIn(hint, repr(verification))
                self.assertEqual([s["stage"] for s in self.history[-1]["attempts"][-2:]], ["fix", "verifier"])
                pv.validate_checkpoint_ancestry(parent, self.history[-1])
        self.assertEqual(tool.calls, [])

    def test_fix_continues_worker_and_fresh_review_only_sees_current_draft(self):
        client = Client("method", "first draft", "1. Missing sign", "second draft", "pass")
        self.assertEqual(self.solve(client)["raw_response"], "second draft")
        work, review = [messages for messages, _ in client.calls[-2:]]
        self.assertEqual(work[:2], client.calls[1][0])
        self.assertEqual(work[2], {"role": "assistant", "content": "first draft"})
        self.assertIn("Missing sign", work[3]["content"])
        self.assertIn("second draft", str(review))
        self.assertNotIn("first draft", str(review))
        self.assertNotIn("Missing sign", str(review))
        self.assertEqual(self.counts()["passed"], 1)

    def test_second_fix_is_final_but_never_claims_pass(self):
        client = Client("plan", "draft", "1. Check units", "fix one", "1. Check sign", "fix two")
        self.assertEqual(self.solve(client)["raw_response"], "fix two")
        self.assertEqual(len(client.calls[-1][0]), 6)
        self.assertEqual(self.counts(), dict(groups=1, passed=0, unverified=1, planner_calls=1,
                                             worker_calls=1, verifier_calls=2, fix_calls=2))

    def test_bad_reviews_do_not_pass_and_retry_does_not_resolve(self):
        for bad in ("", "PASS except part b", ("PASS", "length"), RuntimeError("private")):
            with self.subTest(bad=bad):
                client = Client("plan", "draft", bad, "PASS")
                self.assertNotEqual(self.solve(client)["status"], "ok")
                parent = self.history[-1]
                self.assertEqual(self.solve(client, checkpoint=parent)["raw_response"], "draft")
                self.assertEqual(client.calls[2], client.calls[3])
                pv.validate_checkpoint_ancestry(parent, self.history[-1])
                self.assertEqual(len(pv.checkpoint_requests(self.history[-1])), 4)
                self.assertEqual(self.counts()["verifier_calls"], 2)
                self.assertEqual(len(parent["attempts"]), 3)

    def test_stage_resume_at_every_boundary(self):
        stages = ["plan", "draft", "1. Wrong units", "revision", "1. Missing part", "last"]
        for index in range(6):
            with self.subTest(index=index):
                client = Client(*stages[:index], ("fragment", "length"), *stages[index:])
                self.assertEqual(self.solve(client)["status"], "truncated")
                self.assertEqual(self.solve(client, checkpoint=self.history[-1])["raw_response"], "last")
                self.assertEqual(len(client.calls), 7)

    def test_changed_input_or_history_rejected(self):
        self.solve(Client("plan", "draft", "PASS"))
        parent = self.history[-1]
        with self.assertRaises(HarnessError):
            pv.solve(Client(), "Other instructions.", self.task, None, checkpoint=parent)
        changed = deepcopy(parent)
        changed["attempts"][0]["request"]["raw_response"] = "different"
        with self.assertRaises(HarnessError):
            pv.validate_checkpoint_ancestry(parent, changed)
        changed["attempts"].append(changed["attempts"][-1])
        with self.assertRaises(HarnessError):
            self.solve(Client(), checkpoint=changed)
