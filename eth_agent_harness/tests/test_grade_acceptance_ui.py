"""Accept saved combined grader scores using invented local records only."""
from copy import deepcopy
import json
from unittest.mock import patch

from eth_harness.storage import HarnessError
from eth_harness.ui_server import ExamDemoClient, UIApp, make_server
import test_assessment_store as assessment_fixtures
import test_ui as fixtures


class WeightedPipeline(assessment_fixtures.FakePipeline):
    """Award invented partial marks, so accepting a sum cannot average percents."""

    def grade(self, case):
        result = super().grade(case)
        fraction = {"1a": 1.0, "1b": 0.5, "2": 0.0}[case["question_id"]]
        result["points"] *= fraction
        for score in result["scores"]:
            score["points"] *= fraction
        result["verdict"] = {1.0: "correct", 0.5: "partially_correct", 0.0: "incorrect"}[fraction]
        return result


class AcceptanceFixtures:
    def saved_run(self):
        exam_id = self.app.exam_store.catalog()[0]["id"]
        return self.app.exam_store.run_exam(exam_id, ExamDemoClient())

    def assessment(self, run_id, *, failed=(), kind="grading", selected=None):
        run = self.app.exam_store.run(run_id)
        materials, inventory = [], []
        for answer, maximum in zip(run["answers"], (2, 3, 5)):
            materials.append({"answer_id": answer["id"], "question": "Invented mechanics question.",
                              "reference_solution": "", "rubric": [
                                  {"id": "correct", "description": "Correct calculation.", "max_points": maximum}]})
            inventory.append({"question_id": answer["id"], "answer_id": answer["id"],
                              "problem": answer["problem"], "subproblem": answer["subproblem"],
                              "max_points": maximum, "rubric_max_points": maximum})
        if selected is not None:
            materials = [item for item in materials if item["answer_id"] in selected]
        return self.app.assessment_store.assess(
            run, materials, WeightedPipeline(failed=failed), inventory=inventory, kind=kind, concurrency=1)

    def acceptance(self, run_id, assessment, revision=0):
        return {"run_id": run_id, "assessment_id": assessment["id"], "revision": revision}

    def active(self, *, identifier="invented-active-job", **metadata):
        self.app._jobs[identifier] = {"id": identifier, "status": "running", "kind": "assessment",
                                      "run_id": None, **metadata}
        self.app._active[identifier] = None


class GradeAcceptanceWorkflowTests(AcceptanceFixtures, fixtures.UITestCase):
    def setUp(self):
        super().setUp()
        self.app = UIApp(self.root, demo_only=True)

    def test_saved_weighted_total_becomes_final_score_offline_and_survives_reload(self):
        run_id = self.saved_run()
        assessment = self.assessment(run_id)
        assessment_before = deepcopy(assessment)
        run_before = self.app.exam_store.run(run_id)
        with patch("eth_harness.__main__.make_client", side_effect=AssertionError("Acceptance is offline")):
            result = self.app.accept_grader_score(self.acceptance(run_id, assessment))
        grading = result["grading"]
        self.assertTrue(grading["finalized"])
        self.assertEqual(grading["revision"], 1)
        self.assertEqual(grading["summary"]["points"], 3.5)
        self.assertEqual(grading["summary"]["max_points"], 10)
        self.assertEqual(grading["summary"]["percent"], 35)
        self.assertEqual([(item["id"], item["points"], item["max_points"]) for item in grading["items"]],
                         [("1a", 2, 2), ("1b", 1.5, 3), ("2", 0, 5)])
        self.assertEqual(grading["source"], {"kind": "model_assessment", "assessment_id": assessment["id"],
                                             "model": assessment["model"], "policy": "provided_points",
                                             "provisional": True})
        self.assertEqual(result["answers"], run_before["answers"])
        self.assertEqual(result["raw_response"], run_before["raw_response"])
        self.assertEqual(result["grade_history"][0]["grading"], run_before["grading"])
        self.assertEqual(self.app.assessment_store.get(assessment["id"]), assessment_before)
        reopened = UIApp(self.root, demo_only=True)
        self.assertEqual(reopened.exam_run_detail(run_id), result)
        history = reopened.exam_detail(result["exam_id"])["runs"]
        self.assertEqual(history[0]["grading"]["summary"]["percent"], 35)
        self.assertEqual(history[0]["grading"]["source"], grading["source"])

    def test_existing_manual_notes_survive_acceptance_and_prior_grade_stays_in_history(self):
        run_id = self.saved_run()
        run = self.app.exam_store.run(run_id)
        items = deepcopy(run["grading"]["items"])
        for item in items:
            item.update(points=0, notes="Invented human review note.")
        previous = self.app.manual_grade({"run_id": run_id, "revision": 0, "finalized": False, "items": items})
        assessment = self.assessment(run_id)
        accepted = self.app.accept_grader_score(self.acceptance(run_id, assessment, revision=1))
        self.assertEqual(accepted["grade_history"][-1]["grading"], previous["grading"])
        self.assertTrue(all(item["notes"] == "Invented human review note." for item in accepted["grading"]["items"]))
        self.assertEqual(accepted["grading"]["summary"]["percent"], 35)

    def test_payload_requires_only_saved_identifiers_and_an_integer_revision(self):
        run_id = self.saved_run()
        assessment = self.assessment(run_id)
        payload = self.acceptance(run_id, assessment)
        before = self.app.exam_store._record_path(run_id).read_bytes()
        invalid = [None, [], {}, {"run_id": run_id},
                   {key: value for key, value in payload.items() if key != "revision"},
                   {**payload, "score": 100}, {**payload, "points": 10},
                   {**payload, "items": []}, {**payload, "model": "browser-forged-grader"},
                   *({**payload, "revision": value} for value in (True, False, -1, 0.0, "0", None)),
                   {**payload, "run_id": "../outside"}, {**payload, "assessment_id": "../outside"}]
        for candidate in invalid:
            with self.subTest(payload=candidate), self.assertRaises(HarnessError):
                self.app.accept_grader_score(candidate)
            self.assertEqual(self.app.exam_store._record_path(run_id).read_bytes(), before)

    def test_stale_revision_does_not_overwrite_a_newer_grade(self):
        run_id = self.saved_run()
        assessment = self.assessment(run_id)
        payload = self.acceptance(run_id, assessment)
        accepted = self.app.accept_grader_score(payload)
        with self.assertRaisesRegex(HarnessError, "changed|reload|Reload"):
            self.app.accept_grader_score(payload)
        self.assertEqual(self.app.exam_store.run(run_id), accepted)

    def test_assessment_for_a_different_run_cannot_be_accepted(self):
        selected, other = self.saved_run(), self.saved_run()
        assessment = self.assessment(other)
        before = self.app.exam_store.run(selected)
        with self.assertRaises(HarnessError):
            self.app.accept_grader_score(self.acceptance(selected, assessment))
        self.assertEqual(self.app.exam_store.run(selected), before)

    def test_failed_partial_test_and_selected_subset_assessments_cannot_finalize(self):
        run_id = self.saved_run()
        before = self.app.exam_store.run(run_id)
        assessments = [self.assessment(run_id, failed={"1a"}),
                       self.assessment(run_id, failed={"1a", "1b", "2"}),
                       self.assessment(run_id, kind="test"),
                       self.assessment(run_id, selected={"1a"})]
        for assessment in assessments:
            with self.subTest(status=assessment["status"], kind=assessment["kind"]), self.assertRaises(HarnessError):
                self.app.accept_grader_score(self.acceptance(run_id, assessment))
            self.assertEqual(self.app.exam_store.run(run_id), before)

    def test_active_solving_or_grading_for_this_run_blocks_acceptance(self):
        run_id = self.saved_run()
        assessment = self.assessment(run_id)
        before = self.app.exam_store.run(run_id)
        for metadata in ({"run_id": run_id}, {"kind": "exam", "source_run_id": run_id},
                         {"kind": "pdf", "source_run_id": run_id}):
            with self.subTest(metadata=metadata):
                self.active(**metadata)
                with self.assertRaises(HarnessError):
                    self.app.accept_grader_score(self.acceptance(run_id, assessment))
                self.assertEqual(self.app.exam_store.run(run_id), before)
                self.app._active.clear()
                self.app._jobs.clear()

    def test_unrelated_jobs_at_capacity_do_not_block_local_acceptance(self):
        run_id = self.saved_run()
        assessment = self.assessment(run_id)
        for index in range(4):
            self.active(identifier=f"invented-other-job-{index}", run_id="run_" + str(index + 1) * 32)
        result = self.app.accept_grader_score(self.acceptance(run_id, assessment))
        self.assertEqual(result["grading"]["summary"]["percent"], 35)
        self.assertEqual(len(self.app.status()["active_jobs"]), 4)

    def test_running_saved_solver_snapshot_cannot_be_finalized(self):
        run_id = self.saved_run()
        assessment = self.assessment(run_id)
        run = self.app.exam_store.run(run_id)
        run["status"] = "running"
        self.app.exam_store._write(run)
        with self.assertRaises(HarnessError):
            self.app.accept_grader_score(self.acceptance(run_id, assessment))
        self.assertEqual(self.app.exam_store.run(run_id), run)

    def test_status_advertises_acceptance_without_reading_exam_or_assessment_data(self):
        with patch.object(self.app.exam_store, "catalog", side_effect=AssertionError("No exam discovery")), \
                patch.object(self.app.assessment_store, "_history", side_effect=AssertionError("No history read")):
            self.assertIs(self.app.status()["can_accept_grader_score"], True)


class GradeAcceptanceHTTPTests(AcceptanceFixtures, fixtures.UITestCase):
    request = fixtures.UIHTTPTests.request
    route = "/api/exam-assessment-accept"

    def setUp(self):
        super().setUp()
        with patch("eth_harness.ui_server.LocalServer", fixtures.MemoryServer):
            self.server = make_server(self.root, port=0, demo_only=True)
        self.app = self.server.app

    def test_authenticated_post_forwards_selection_and_returns_updated_run(self):
        payload = {"run_id": "run_" + "a" * 32, "assessment_id": "assessment_" + "b" * 32, "revision": 0}
        result = {"id": payload["run_id"], "grading": {"finalized": True}}
        with patch.object(self.app, "accept_grader_score", return_value=result) as accept:
            status, headers, body = self.request(self.route, "POST", payload)
        self.assertEqual(status, 200)
        self.assertEqual(headers["content-type"], "application/json; charset=utf-8")
        self.assertEqual(json.loads(body), result)
        accept.assert_called_once_with(payload)

    def test_cross_origin_or_unauthenticated_post_never_accepts_any_score(self):
        cases = [({}, False), ({"X-UI-Token": "invented-wrong-token"}, False),
                 ({"Host": "attacker.invalid:8765"}, True), ({"Origin": "https://attacker.invalid"}, True),
                 ({"Sec-Fetch-Site": "cross-site"}, True)]
        with patch.object(self.app, "accept_grader_score", side_effect=AssertionError("No unauthorized acceptance")) as accept:
            for headers, authenticated in cases:
                with self.subTest(headers=headers, authenticated=authenticated):
                    self.assertEqual(self.request(self.route, "POST", {}, headers=headers,
                                                  authenticated=authenticated)[0], 400)
            accept.assert_not_called()

    def test_get_request_cannot_finalize_a_score(self):
        with patch.object(self.app, "accept_grader_score", side_effect=AssertionError("GET cannot accept marks")) as accept:
            self.assertGreaterEqual(self.request(self.route)[0], 400)
            accept.assert_not_called()

    def test_saved_weighted_score_can_be_accepted_over_http_without_a_model_call(self):
        run_id = self.saved_run()
        assessment = self.assessment(run_id)
        with patch("eth_harness.__main__.make_client", side_effect=AssertionError("Acceptance is offline")):
            status, _, body = self.request(self.route, "POST", self.acceptance(run_id, assessment))
        self.assertEqual(status, 200)
        result = json.loads(body)
        self.assertEqual(result["grading"]["summary"]["percent"], 35)
        self.assertTrue(result["grading"]["finalized"])
        self.assertEqual(self.app.exam_store.run(run_id), result)

    def test_browser_cannot_supply_forged_totals_or_accept_with_stale_revision(self):
        run_id = self.saved_run()
        assessment = self.assessment(run_id)
        payload = self.acceptance(run_id, assessment)
        before = self.app.exam_store.run(run_id)
        for changes in ({"points": 10, "max_points": 10}, {"exam_score": {"percent": 100}}, {"revision": 1}):
            with self.subTest(changes=changes):
                status, _, body = self.request(self.route, "POST", {**payload, **changes})
                self.assertEqual(status, 400)
                self.assertIn("error", json.loads(body))
                self.assertEqual(self.app.exam_store.run(run_id), before)
