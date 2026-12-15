"""Post-solver PDF references using only invented local files and fake models."""

from copy import deepcopy
import json
import stat
import unittest
from unittest.mock import patch

from eth_harness.grading_contracts import grading_mode
from eth_harness.run_solutions import RunSolutionStore
from eth_harness.storage import HarnessError
from eth_harness.structured_exams import prepare_grading
from test_pdf_pages import invented_pdf
from test_pdf_runs import PdfFixtures


class RunSolutionTests(PdfFixtures, unittest.TestCase):
    def setUp(self):
        super().setUp()
        self.plan["solution_document_id"] = None
        for batch in self.plan["batches"]:
            batch["solution_pages"] = []
        self.run, self.client, _ = self.solve()
        self.attachments = RunSolutionStore(self.root)
        self.document_id = next(item["id"] for item in self.library.catalog()
                                if item["filename"] == self.solutions.name)
        self.payload = {"document_id": self.document_id,
                        "assignments": [{"answer_id": "batch_1_q_1", "pages": [4, 2]},
                                        {"answer_id": "batch_1_q_2", "pages": [4, 2]}]}

    def cases(self):
        return prepare_grading(self.run, self.store.structured_bundle_for_run(self.run))["cases"]

    def save(self, payload=None):
        return self.attachments.save(self.run, self.library, payload or self.payload)

    def test_default_selection_groups_only_real_returned_answers_without_reading_sources(self):
        with patch.object(self.library, "document", side_effect=AssertionError("source access")), \
                patch.object(self.library, "render", side_effect=AssertionError("source access")):
            selected = self.attachments.selection(self.run)
        self.assertEqual(selected, {"run_id": self.run["id"], "document": None, "assignments": [],
                                   "groups": [{"id": "batch_1", "label": "Problem 1", "answer_ids": ["batch_1_q_1", "batch_1_q_2"]},
                                              {"id": "batch_2", "label": "Problem 2", "answer_ids": ["batch_2_q_1"]}],
                                   "saved": False})
        self.assertFalse(self.attachments.area.exists())

    def test_existing_pre_solver_solution_selection_is_available_without_sidecar(self):
        self.plan["solution_document_id"] = self.document_id
        self.plan["batches"][0]["solution_pages"] = [4]
        run, _, _ = self.solve()
        self.solutions.unlink()
        selected = self.attachments.selection(run)
        self.assertEqual(selected["document"], run["solution_pdf_document"])
        self.assertFalse(selected["saved"])
        self.assertEqual(selected["assignments"], [{"answer_id": "batch_1_q_1", "pages": [4]},
                                                   {"answer_id": "batch_1_q_2", "pages": [4]}])

    def test_save_deduplicates_page_rendering_and_snapshots_with_private_permissions(self):
        with patch.object(self.library, "render", wraps=self.library.render) as render:
            selected = self.save()
        self.assertTrue(selected["saved"])
        self.assertEqual(selected["assignments"], self.payload["assignments"])
        self.assertEqual(render.call_count, 1)
        self.assertEqual(render.call_args.args, (self.document_id, [4, 2]))
        path = self.attachments.area / (self.run["id"] + ".json")
        stored = json.loads(path.read_text())
        self.assertEqual(set(stored["page_images"]), {"4", "2"})
        self.assertEqual(stat.S_IMODE(path.stat().st_mode), 0o600)
        self.assertEqual(stat.S_IMODE(self.attachments.area.stat().st_mode), 0o700)

    def test_references_survive_source_removal_and_never_mutate_solver_or_cases(self):
        before_run = deepcopy(self.run)
        before_disk = self.store._record_path(self.run["id"]).read_bytes()
        cases = self.cases()
        before_cases = deepcopy(cases)
        self.save()
        self.solutions.unlink()
        self.exam.unlink()
        references = RunSolutionStore(self.root).apply(self.run, cases)
        self.assertEqual(grading_mode(references[0]), "solution")
        self.assertEqual(grading_mode(references[1]), "solution")
        self.assertEqual(grading_mode(references[2]), "reference_free")
        self.assertEqual([image["path"].split("/")[-1] for image in references[0]["reference_images"]],
                         ["page_0004.png", "page_0002.png"])
        self.assertEqual(self.run, before_run)
        self.assertEqual(cases, before_cases)
        self.assertEqual(self.store._record_path(self.run["id"]).read_bytes(), before_disk)
        for messages, _ in self.client.calls:
            for image in references[0]["reference_images"]:
                self.assertNotIn(image["path"], repr(messages))
            # Page four has unique dimensions; other invented pages can share
            # pixel values with question pages despite being different PDFs.
            self.assertNotIn(references[0]["reference_images"][0]["data_url"], repr(messages))

    def test_apply_preserves_unassigned_references_and_returns_detached_values(self):
        self.save()
        cases = self.cases()
        cases[2]["reference_solution"] = "Previously supplied reference."
        cases[2]["reference_images"] = deepcopy(cases[2]["images"])
        cases[0]["reference_solution"] = "Existing text remains useful."
        original = deepcopy(cases)
        selected = self.attachments.apply(self.run, cases)
        self.assertEqual(selected[2], cases[2])
        self.assertEqual(selected[0]["reference_solution"], "Existing text remains useful.")
        selected[0]["reference_images"][0]["path"] = "changed.png"
        selected[2]["answer"]["text"] = "Changed"
        self.assertEqual(cases, original)
        self.assertNotEqual(self.attachments.apply(self.run, cases)[0]["reference_images"][0]["path"], "changed.png")

    def test_no_sidecar_apply_leaves_values_unchanged_but_detached(self):
        cases = self.cases()
        selected = self.attachments.apply(self.run, cases)
        self.assertEqual(selected, cases)
        selected[0]["answer"]["text"] = "Changed"
        self.assertNotEqual(selected, cases)

    def test_text_runs_group_subparts_by_problem_with_stable_ids(self):
        run = deepcopy(self.run)
        run.pop("source_mode")
        selected = self.attachments.selection(run)
        groups = selected["groups"]
        self.assertEqual([group["answer_ids"] for group in groups],
                         [["batch_1_q_1", "batch_1_q_2"], ["batch_2_q_1"]])
        reordered = {**run, "answers": list(reversed(run["answers"]))}
        self.assertEqual({group["label"]: group["id"] for group in groups},
                         {group["label"]: group["id"] for group in self.attachments.selection(reordered)["groups"]})

    def test_reuses_complete_text_problem_ranges_for_the_target_answer_ids(self):
        source = deepcopy(self.run)
        source.pop("source_mode")
        self.attachments.save(source, self.library, self.payload)
        target = deepcopy(source)
        target["id"] = "run_" + "f" * 32
        target["answers"] = [dict(answer, id="target_" + answer["id"]) for answer in target["answers"]]
        selection = self.attachments.reusable_selection(target, source)
        self.assertEqual(selection["assignments"], [
            {"answer_id": answer["id"], "pages": [4, 2]} for answer in target["answers"][:2]
        ])
        partial = {**self.payload, "assignments": self.payload["assignments"][:1]}
        self.attachments.save(source, self.library, partial)
        self.assertIsNone(self.attachments.reusable_selection(target, source))

    def test_rejects_running_empty_invalid_or_unknown_run_before_source_access(self):
        for change in ({"status": "running"}, {"status": "failed"}, {"answers": []},
                       {"id": "../../bad"}, {"exam_sha256": "bad"}):
            with self.subTest(change=change), \
                    patch.object(self.library, "document", side_effect=AssertionError("source access")), \
                    self.assertRaises(HarnessError):
                self.attachments.save({**self.run, **change}, self.library, self.payload)

    def test_rejects_bad_assignment_shapes_ids_page_duplicates_and_ranges_before_render(self):
        bad_items = [None, [], [{"answer_id": "missing", "pages": [1]}],
                     [{"answer_id": "batch_1_q_1", "pages": [1]}, {"answer_id": "batch_1_q_1", "pages": [2]}],
                     [{"answer_id": "batch_1_q_1", "pages": [1], "extra": True}]]
        bad_items.extend([[{"answer_id": "batch_1_q_1", "pages": pages}]
                          for pages in ([], [1, 1], [0], [5], [True], ["1"], list(range(1, 10)))])
        for items in bad_items:
            with self.subTest(items=items), \
                    patch.object(self.library, "render", side_effect=AssertionError("render")), \
                    self.assertRaises(HarnessError):
                self.save({**self.payload, "assignments": items})
        self.assertFalse(self.attachments.area.exists())

    def test_rejects_missing_unknown_or_extra_payload_fields(self):
        for payload in ({}, {"document_id": "bad", "assignments": self.payload["assignments"]},
                        {**self.payload, "extra": True}, {**self.payload, "document_id": "pdf_" + "f" * 32}):
            with self.subTest(payload=payload), self.assertRaises(HarnessError):
                self.attachments.save(self.run, self.library, payload)

    def test_source_change_during_render_is_rejected_without_persisting(self):
        original = self.library.render

        def changed(identifier, pages, **kwargs):
            invented_pdf(self.solutions, count=5)
            return original(identifier, pages, **kwargs)

        with patch.object(self.library, "render", side_effect=changed), self.assertRaises(HarnessError):
            self.save()
        self.assertFalse(self.attachments.area.exists())

    def test_failed_replacement_preserves_old_sidecar_atomically(self):
        self.save()
        path = self.attachments.area / (self.run["id"] + ".json")
        before = path.read_bytes()
        replacement = {**self.payload, "assignments": [{"answer_id": "batch_2_q_1", "pages": [1]}]}
        with patch("eth_harness.run_solutions.os.replace", side_effect=OSError("invented failure")), self.assertRaises(HarnessError):
            self.save(replacement)
        self.assertEqual(path.read_bytes(), before)
        self.assertEqual(list(self.attachments.area.iterdir()), [path])

    def test_replacing_selection_does_not_modify_parent_or_assessment_inputs(self):
        self.save()
        old_cases = self.attachments.apply(self.run, self.cases())
        frozen = deepcopy(old_cases)
        child = deepcopy(self.run)
        child.update(id="run_" + "f" * 32, parent_id=self.run["id"])
        self.assertFalse(self.attachments.selection(child)["saved"])
        self.attachments.save(child, self.library, {**self.payload, "assignments": [{"answer_id": "batch_2_q_1", "pages": [1]}]})
        self.assertEqual(old_cases, frozen)
        self.assertEqual(self.attachments.selection(self.run)["assignments"], self.payload["assignments"])
        self.assertEqual(self.attachments.selection(child)["assignments"], [{"answer_id": "batch_2_q_1", "pages": [1]}])

    def test_malformed_sidecars_and_wrong_run_association_fail_closed(self):
        self.save()
        path = self.attachments.area / (self.run["id"] + ".json")
        original = json.loads(path.read_text())
        mutations = [lambda item: item.update(schema_version=True),
                     lambda item: item.update(run_id="run_" + "f" * 32),
                     lambda item: item.update(exam_sha256="f" * 64),
                     lambda item: item.update(extra=True),
                     lambda item: item["page_images"].pop("4"),
                     lambda item: item["page_images"]["4"].update(sha256="f" * 64),
                     lambda item: item["page_images"]["4"].update(path="pdf_pages/" + "f" * 64 + "/page_0004.png"),
                     lambda item: item["assignments"][0].update(pages=[4, 4])]
        for mutate in mutations:
            damaged = deepcopy(original)
            mutate(damaged)
            path.write_text(json.dumps(damaged))
            with self.subTest(mutate=mutate), self.assertRaises(HarnessError):
                self.attachments.apply(self.run, self.cases())
        for raw in ("not json", '{"schema_version":1,"schema_version":1}'):
            path.write_text(raw)
            with self.assertRaises(HarnessError):
                self.attachments.selection(self.run)

    def test_symlink_area_and_record_are_rejected(self):
        elsewhere = self.base / "outside"
        elsewhere.mkdir()
        self.attachments.area.parent.mkdir(parents=True, exist_ok=True)
        self.attachments.area.symlink_to(elsewhere, target_is_directory=True)
        with self.assertRaises(HarnessError):
            self.save()
        self.attachments.area.unlink()
        self.attachments.area.mkdir()
        path = self.attachments.area / (self.run["id"] + ".json")
        target = elsewhere / "reference.json"
        target.write_text("unrelated synthetic file")
        path.symlink_to(target)
        with self.assertRaises(HarnessError):
            self.attachments.selection(self.run)
        with self.assertRaises(HarnessError):
            self.save()
        self.assertEqual(target.read_text(), "unrelated synthetic file")

    def test_combined_grader_images_validated_before_save(self):
        with patch("eth_harness.run_solutions.validate_case", side_effect=HarnessError("combined envelope invalid")), \
                self.assertRaises(HarnessError):
            self.save()
        self.assertFalse(self.attachments.area.exists())

    def test_more_than_eight_total_pages_are_rendered_once_in_bounded_groups(self):
        invented_pdf(self.solutions, count=12)
        selected = {**self.payload,
                    "assignments": [{"answer_id": "batch_1_q_1", "pages": list(range(1, 9))},
                                    {"answer_id": "batch_1_q_2", "pages": list(range(5, 13))}]}
        with patch.object(self.library, "render", wraps=self.library.render) as render:
            self.save(selected)
        self.assertEqual([call.args[1] for call in render.call_args_list], [list(range(1, 9)), list(range(9, 13))])
        self.assertEqual(len(self.attachments.apply(self.run, self.cases())[1]["reference_images"]), 8)


if __name__ == "__main__":
    unittest.main()
