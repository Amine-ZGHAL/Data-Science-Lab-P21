"""Synthetic diagram pipeline fixtures only; no real extraction or network."""

import base64
from copy import deepcopy
import hashlib
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

from eth_harness.assessment_store import AssessmentStore
from eth_harness.exams import ExamStore
from eth_harness.grading_pipeline import MajorityGradingPipeline
from eth_harness.image_assets import (image_paths, load_images, load_markdown_images,
                                      multimodal_content, validate_image_snapshots)
from eth_harness.storage import HarnessError
from eth_harness.structured_exams import prepare_grading, validate_questions
from test_question_solver import FakeClient, completed, questions
from test_multimodal_grading import (StreamingClient, image_snapshot, image_urls,
                                     text_content, verdict)


class QuestionImageTests(unittest.TestCase):
    def setUp(self):
        self.temporary = tempfile.TemporaryDirectory()
        self.addCleanup(self.temporary.cleanup)
        self.base = Path(self.temporary.name).resolve()
        self.root = self.base / "app"
        self.root.mkdir()
        self.output = self.base / "invented-extractions"
        self.output.mkdir()
        self.store = ExamStore(self.root, self.output)

    def asset(self, directory, relative="assets/shared.png", color=(20, 80, 160)):
        snapshot = image_snapshot(relative, color)
        path = directory / relative
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(base64.b64decode(snapshot["data_url"].split(",", 1)[1]))
        return snapshot

    def bundle(self):
        directory = self.output / "invented-bundle"
        directory.mkdir()
        shared = self.asset(directory)
        specific = self.asset(directory, "assets/only-first.png", (160, 80, 20))
        document = questions()
        document["questions"][0]["images"] = [shared["path"], specific["path"]]
        document["questions"][1]["images"] = [shared["path"]]
        (directory / "questions.json").write_text(json.dumps(document))
        return directory, document, shared, specific

    def test_structured_solver_sends_only_each_questions_actual_images(self):
        directory, document, shared, specific = self.bundle()
        # These files must never be inspected for baseline solving.
        (directory / "solutions.json").write_text("FORBIDDEN_REFERENCE")
        (directory / "rubric.json").write_text("FORBIDDEN_RUBRIC")
        self.asset(directory, "assets/solution-only.png", (1, 2, 3))
        identifier = self.store.catalog()[0]["id"]
        self.assertEqual(self.store.exam(identifier)["question_images"]["1a"], [shared, specific])
        client = FakeClient(completed(), completed())
        with patch("socket.socket", side_effect=AssertionError("network")):
            run = self.store.run(self.store.run_exam(identifier, client, per_question=True))
        self.assertEqual(image_urls(client.calls[0][0]), [shared["data_url"], specific["data_url"]])
        self.assertEqual(image_urls(client.calls[1][0]), [shared["data_url"]])
        self.assertNotIn("data:image", text_content(client.calls[0][0]))
        self.assertNotIn("SECOND_QUESTION", text_content(client.calls[0][0]))
        self.assertNotIn("FORBIDDEN_REFERENCE", repr(client.calls))
        self.assertNotIn("solution-only", repr(run["question_images"]))
        self.assertEqual(run["structured_questions"], document)
        self.assertEqual(run["question_images"], {"1a": [shared, specific], "1b": [shared]})

    def test_grader_uses_frozen_pixels_after_source_images_change_or_disappear(self):
        directory, _, shared, specific = self.bundle()
        client = FakeClient(completed(), completed())
        identifier = self.store.catalog()[0]["id"]
        run_id = self.store.run_exam(identifier, client, per_question=True)
        (directory / shared["path"]).unlink()
        (directory / specific["path"]).write_bytes(b"changed local source")
        run = self.store.run(run_id)
        detail = self.store.exam(identifier)
        self.assertTrue(detail["image_error"])
        self.assertEqual(detail["runs"][0]["id"], run_id)
        with self.assertRaises(HarnessError):
            self.store.run_exam(identifier, FakeClient(), per_question=True)
        plan = prepare_grading(run, self.store.structured_bundle_for_run(run))
        self.assertEqual(plan["cases"][0]["images"], [shared, specific])
        # Official text reference avoids blind generation in this test.
        for case, material in zip(plan["cases"], plan["materials"]):
            case["reference_solution"] = material["reference_solution"] = "Synthetic correct answer."
        grader = StreamingClient(*[verdict() for _ in range(6)])
        grader.model = "synthetic-vision-grader"
        assessment_store = AssessmentStore(self.root)
        saved = assessment_store.assess(run, plan["materials"], MajorityGradingPipeline(grader),
                                         cases=plan["cases"], inventory=plan["inventory"])
        assessment = assessment_store.get(saved["id"])
        self.assertEqual(assessment["cases"][0]["images"], [shared, specific])
        self.assertEqual(len(grader.calls), 6)
        for messages, budget in grader.calls:
            self.assertIsNone(budget)
            matched = [case for case in plan["cases"] if json.dumps(case["question"]) in text_content(messages)]
            self.assertEqual(len(matched), 1)
            self.assertEqual(image_urls(messages), [image["data_url"] for image in matched[0]["images"]])

    def markdown(self):
        source = self.output / "invented.paddle.md"
        snapshots = [self.asset(self.output, "invented.paddle.assets/page_0001_figure_0001.png"),
                     self.asset(self.output, "invented.paddle.assets/page_0001_figure_0002.png", (3, 2, 1))]
        markdown = ("<!-- PDF page 1 -->\nQuestion: describe the figure.\n"
                    "![figure](invented.paddle.assets/page_0001_figure_0001.png)\n"
                    "Worked solution: ![solution-only](invented.paddle.assets/page_0001_figure_0002.png)\n")
        source.write_text(markdown)
        metadata = {"schema_version": 1, "markdown_sha256": hashlib.sha256(markdown.encode()).hexdigest(),
                    "images": [{"id": Path(image["path"]).stem, "path": image["path"], "source_page": 1}
                               for image in snapshots]}
        source.with_suffix(".images.json").write_text(json.dumps(metadata))
        document = questions()
        document["questions"][0]["images"] = [snapshots[0]["path"]]
        response = {key: document[key] for key in ("context", "questions", "warnings")}
        return source, snapshots, response

    def test_markdown_inventory_links_images_during_preparation_before_isolated_solving(self):
        _, snapshots, response = self.markdown()
        client = FakeClient(completed(response), completed(), completed())
        identifier = self.store.catalog()[0]["id"]
        run = self.store.run(self.store.run_exam(identifier, client, per_question=True))
        preparation = json.loads(client.calls[0][0][1]["content"])
        self.assertEqual(len(preparation["diagram_inventory"]), 2)
        self.assertNotIn("data_url", repr(preparation))
        self.assertEqual(image_urls(client.calls[1][0]), [snapshots[0]["data_url"]])
        self.assertIsInstance(client.calls[2][0][1]["content"], str)
        self.assertEqual(run["question_images"], {"1a": [snapshots[0]]})
        self.assertTrue(any("not linked" in warning for warning in run["solver_questions"]["warnings"]))

    def test_unknown_preparation_image_fails_without_solving_or_reading_the_path(self):
        _, _, response = self.markdown()
        response["questions"][0]["images"] = ["assets/not-in-inventory.png"]
        client = FakeClient(completed(response))
        identifier = self.store.catalog()[0]["id"]
        run = self.store.run(self.store.run_exam(identifier, client, per_question=True))
        self.assertEqual(len(client.calls), 1)
        self.assertEqual(run["status"], "failed")
        self.assertEqual(run["question_images"], {})

    def test_missing_diagram_and_stale_inventory_fail_before_any_request(self):
        directory, _, shared, _ = self.bundle()
        (directory / shared["path"]).unlink()
        client = FakeClient()
        with self.assertRaises(HarnessError):
            self.store.run_exam(self.store.catalog()[0]["id"], client, per_question=True)
        self.assertEqual(client.calls, [])
        # Use another isolated output for Markdown inventory validation.
        for file in (directory / "questions.json",):
            file.unlink()
        source, _, _ = self.markdown()
        source.write_text("changed Markdown")
        with self.assertRaises(HarnessError):
            self.store.run_exam(self.store.catalog()[0]["id"], client, per_question=True)
        self.assertEqual(client.calls, [])

    def test_paths_symlinks_and_damaged_snapshots_are_rejected(self):
        for value in ("../secret.png", "/tmp/pixel.png", "assets/../pixel.png", "assets\\pixel.png",
                      "https://example.org/pixel.png", ".env", "assets/./pixel.png", "assets/.hidden.png"):
            with self.subTest(value=value), self.assertRaises(HarnessError):
                image_paths([value])
        image = self.asset(self.output)
        (self.output / "linked").symlink_to(self.output / "assets", target_is_directory=True)
        with self.assertRaises(HarnessError):
            load_images(self.output, ["linked/shared.png"])
        corrupted = {**image, "sha256": "0" * 64}
        with self.assertRaises(HarnessError):
            validate_image_snapshots([corrupted])
        self.assertEqual(multimodal_content("text only", []), "text only")

    def test_missing_saved_image_mapping_cannot_silently_remove_diagrams_from_grading(self):
        self.bundle()
        client = FakeClient(completed(), completed())
        run = self.store.run(self.store.run_exam(self.store.catalog()[0]["id"], client, per_question=True))
        del run["question_images"]
        self.store._write(run)
        with self.assertRaises(HarnessError):
            self.store.run(run["id"])

    def test_changed_inventory_keeps_saved_markdown_history_accessible(self):
        source, _, response = self.markdown()
        client = FakeClient(completed(response), completed(), completed())
        identifier = self.store.catalog()[0]["id"]
        run_id = self.store.run_exam(identifier, client, per_question=True)
        source.with_suffix(".images.json").write_text("invalid inventory")
        detail = self.store.exam(identifier)
        self.assertTrue(detail["image_error"])
        self.assertEqual(detail["runs"][0]["id"], run_id)
        self.assertTrue(self.store.run(run_id)["question_images"])

    def test_old_text_only_documents_and_runs_keep_their_shape(self):
        document = questions()
        self.assertEqual(validate_questions(document), document)
        source = self.output / "text-only.md"
        source.write_text("Invented text-only question.")
        client = FakeClient(completed({"answers": [{"id": "1a", "problem": "1", "subproblem": "a",
                                                   "answer": "five", "selected_option": "B"}]}))
        run = self.store.run(self.store.run_exam(self.store.catalog()[0]["id"], client))
        self.assertNotIn("question_images", run)
        self.assertEqual(load_markdown_images(source, source.read_text()), [])


if __name__ == "__main__":
    unittest.main()
