"""Synthetic course retrieval through the browser and CLI run entry points."""
from argparse import Namespace
from contextlib import redirect_stdout
from io import StringIO
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import time
import unittest
from unittest.mock import patch

from eth_harness.__main__ import dispatch
from eth_harness.client import ClientError
from eth_harness.course_retrieval import retrieve_course_passages
from eth_harness.exams import _exam_id
from eth_harness.ui_server import UIApp
from test_markdown_freeform_runs import Formatter, FreeSolver
from test_markdown_numbered_group_runs import NumberedStructurer, numbered_exam
from test_markdown_subquestion_runs import data


class CourseRetrievalTests(unittest.TestCase):
    def test_bm25_ranks_keyword_matches_and_skips_duplicates_and_empty_queries(self):
        chunks = [
            ({"id": identifier, "topic": topic, "heading": "", "source": "demo.md", "content": content}, keywords)
            for identifier, topic, content, keywords in (
                ("weak", "First method", "See impact for other methods.", ""),
                ("strong", "Impact", "Preserve momentum during a collision.", "impact collision"),
                ("duplicate", "Impact", "Preserve momentum during a collision.", "impact collision"),
                ("unrelated", "Thermodynamics", "Heat flows to the colder body.", ""),
            )
        ]
        result = retrieve_course_passages(chunks, {"matching": "Determine impact!",
                                                   "missing": "Find buckling", "empty": "1.2"})
        self.assertEqual([row["id"] for row in result["matching"]], ["strong", "weak"])
        self.assertEqual(result["missing"], [])
        self.assertEqual(result["empty"], [])

    def test_ui_and_cli_reuse_splits_and_freeze_matching_passages(self):
        with TemporaryDirectory() as directory:
            root = Path(directory)
            source = root / "source"
            source.mkdir()
            exam = "synthetic.llm.md"
            markdown, whole, targets = numbered_exam(1)
            (source / exam).write_text(markdown, encoding="utf-8")
            course = root / "results" / "course_chunks" / "sample.chunks.jsonl"
            course.parent.mkdir(parents=True)
            row = {"id": "p1", "source": "sample.llm.md", "page_start": 1, "page_end": 1,
                   "heading": "Arithmetic", "topic": "Invented arithmetic", "keywords": ["target_1_1"],
                   "content": "COURSE_MARKER Add both quantities."}
            course.write_text(json.dumps(row) + "\n", encoding="utf-8")
            structurer = NumberedStructurer(whole, targets)
            solver = FreeSolver(failures={"md_1_q_1": ClientError("Synthetic failure")})
            formatter = Formatter()
            clients = {"solver": solver, "formatter": formatter, "structuring": structurer}
            app = UIApp(root, exam_output=source)
            exam_id = _exam_id(exam)
            self.assertEqual(app.exam_detail(exam_id)["course_chunk_files"], [course.name])

            with patch("eth_harness.__main__.make_client", side_effect=lambda root, role, **kwargs: clients[role]), \
                    patch.object(UIApp, "_limited_client", side_effect=lambda client, *args: client):
                job_id = app.start_exam_run({"exam_id": exam_id, "model": "", "course_chunks": course.name})["job_id"]
                for _ in range(400):
                    job = app.job(job_id)
                    if job["status"] != "running":
                        break
                    time.sleep(0.01)
                self.assertEqual(job["status"], "done", job)
                run = app.exam_store.run(job["run_id"])
                self.assertEqual(len(structurer.calls), 2)
                self.assertNotIn("COURSE_MARKER", repr(structurer.calls))
                self.assertNotIn("COURSE_MARKER", repr(formatter.calls))
                self.assertNotIn("COURSE_MARKER", repr(run["solver_questions"]))
                payload = next(data(messages) for messages, _ in solver.calls
                               if data(messages)["question_id"] == "md_1_q_1")
                self.assertEqual(payload["course_passages"][0]["content"], row["content"])
                self.assertEqual(run["course_passages"]["md_1_q_1"], payload["course_passages"])

                row["content"] = "Replacement course text."
                course.write_text(json.dumps(row) + "\n", encoding="utf-8")
                retry_solver = FreeSolver()
                retry_id = app.exam_store.retry_run(run["id"], retry_solver, question_id="md_1_q_1",
                                                    formatter_factory=lambda: formatter)
                self.assertEqual(app.exam_store.run(retry_id)["course_passages"], run["course_passages"])
                self.assertIn("COURSE_MARKER", repr(retry_solver.calls))

                clients["solver"] = FreeSolver()
                with redirect_stdout(StringIO()) as stdout:
                    dispatch(Namespace(command="exam-run", exam=exam, extractor_output=source, model="",
                                       solver="baseline", course_chunks=course.name, three_solvers=False), root)
                self.assertIn("Saved run", stdout.getvalue())
                self.assertEqual(len(structurer.calls), 2)
                self.assertIn("Replacement course text.", repr(clients["solver"].calls))
