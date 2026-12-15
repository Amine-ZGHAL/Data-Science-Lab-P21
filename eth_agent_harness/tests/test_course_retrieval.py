"""Synthetic course retrieval through the browser and CLI run entry points."""
from argparse import Namespace
from contextlib import redirect_stderr, redirect_stdout
from io import StringIO
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import time
import unittest
from unittest.mock import Mock, patch

from eth_harness.__main__ import dispatch
from eth_harness import course_chunker
from eth_harness.client import ClientError, Completion
from eth_harness.course_retrieval import CourseQuery, load_course_chunks, retrieve_course_passages
from eth_harness.exams import _exam_id
from eth_harness.markdown_subquestion_runs import run_subquestions
from eth_harness.ui_server import UIApp
from test_markdown_freeform_runs import Formatter, FreeSolver
from test_markdown_numbered_group_runs import NumberedStructurer, numbered_exam
from test_markdown_subquestion_runs import data
from test_multimodal_grading import image_snapshot
import test_separated_diagram_pipeline as separated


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
        self.assertEqual([row["id"] for row in result["matching"]], ["strong"])
        self.assertEqual(result["missing"], [])
        self.assertEqual(result["empty"], [])

    def test_methods_win_for_calculations_and_figures_require_an_explicit_task(self):
        chunks = [
            ({"id": "figure", "topic": "Swing rod pivot", "heading": "", "source": "demo.md",
              "content": "# Geometry\nFigure 1. Rod setup.\n> **Figure description:** A rod swings about a pivot."},
             "swing rod pivot coordinates"),
            ({"id": "tagged", "topic": "Swing setup", "heading": "", "source": "demo.md",
              "content": "A rod is drawn by a pivot.", "kind": "figure_only"}, "swing rod pivot"),
            ({"id": "method", "topic": "Energy conservation", "heading": "", "source": "demo.md",
              "content": "With conservative forces, mechanical energy is constant.\n"
                         "> **Figure description:** A rod swings down."}, "speed after swinging downward"),
            ({"id": "unrelated", "topic": "Transmission ratios", "heading": "", "source": "demo.md",
              "content": "Relate the speeds of the input and output gears."}, "drive train gears"),
        ]
        matches = retrieve_course_passages(chunks, {
            "calculate": CourseQuery("Find the rod speed after swinging downward.", diagrams="Pivot coordinates."),
            "inspect": CourseQuery("Identify the pivot in the figure.", diagrams="Rod swing coordinates."),
            "unmatched": CourseQuery("Find buckling.", diagrams="Input and output gears."),
        })
        self.assertEqual([row["id"] for row in matches["calculate"]], ["method"])
        self.assertIn("Figure description", matches["calculate"][0]["content"])
        self.assertEqual(len(matches["inspect"]), 1)
        self.assertIn(matches["inspect"][0]["id"], ("figure", "tagged"))
        self.assertNotIn("kind", matches["inspect"][0])
        self.assertEqual(matches["unmatched"], [])

    def test_chunker_exports_source_lines_and_kind_without_rewriting(self):
        with TemporaryDirectory() as directory:
            root = Path(directory)
            output = root / "results" / "course_chunks" / "sample.chunks.jsonl"
            output.parent.mkdir(parents=True)
            sections = course_chunker._sections("<!-- PDF page 2 -->\n# Example\nEnergy equation: $T+V=C$.\n")
            plans = [(Path("sample.llm.md"), "summary", heading, lines) for heading, lines in sections]
            client = Mock()
            client.complete.return_value = Completion(json.dumps({"chunks": [{
                "start_line": 2, "end_line": 2, "topic": "Energy", "keywords": ["speed from a height drop"],
                "kind": "theory",
            }]}), 0, 0, "stop")
            self.assertEqual(course_chunker._write_chunks(output, plans, lambda: client), 1)
            row = json.loads(output.read_text())
            self.assertEqual((row["line_start"], row["page_start"], row["kind"], row["content"]),
                             (3, 2, "theory", "Energy equation: $T+V=C$."))
            _, indexed = load_course_chunks(root, output.name)
            selected = retrieve_course_passages(indexed, {"synthetic": CourseQuery("Find speed from a height drop.")})
            self.assertEqual(selected["synthetic"][0]["content"], row["content"])
            self.assertNotIn("kind", selected["synthetic"][0])

    def test_sections_preserve_summary_continuations_and_split_compact_topics(self):
        markdown = ("<!-- PDF page 1 -->\n# Contents\n## Index entry\nList of topics\n"
                    "# Course material\n## First method\nInitial definition.\n"
                    "<!-- PDF page 2 -->\nContinuation of the definition.\n"
                    "## Second method\nAnother definition.\n")
        summary = list(course_chunker._sections(markdown))
        self.assertEqual([heading for heading, _ in summary], ["Course material"])
        compact = list(course_chunker._sections(markdown, "cheatsheet"))
        self.assertEqual([heading for heading, _ in compact], ["First method", "Second method"])
        first_lines = [line.text for line in compact[0][1]]
        self.assertEqual(first_lines, ["## First method", "Initial definition.", "Continuation of the definition."])

    def test_unheaded_pages_split_without_breaking_display_math(self):
        markdown = ("<!-- PDF page 1 -->\nFor fixed inputs:\n$$\n"
                    "<!-- PDF page 2 -->\n\\begin{aligned}x &= 2\\end{aligned}\n$$\n"
                    "<!-- PDF page 3 -->\nDifferent method.\n")
        parts = [lines for _, lines in course_chunker._sections(markdown, "formulas")]
        self.assertEqual(len(parts), 2)
        self.assertEqual([(line.number, line.page) for line in parts[0]], [(2, 1), (3, 1), (5, 2), (6, 2)])
        self.assertEqual(parts[1][0].text, "Different method.")

    def test_oversized_sections_prefer_a_subheading_boundary(self):
        markdown = "# Root\nDefinition and explanation.\n\n## Specific rule\nA rule with a formula.\n"
        with patch.object(course_chunker, "SECTION_TARGET_CHARS", 48):
            parts = list(course_chunker._sections(markdown))
        self.assertEqual([heading for heading, _ in parts], ["Root", "Root > Specific rule"])
        self.assertEqual(parts[1][1][0].text, "## Specific rule")

    def test_cli_builds_one_retrievable_corpus_with_all_document_types(self):
        with TemporaryDirectory() as directory:
            root = Path(directory)
            names = ["Demo_Summary", "Demo_Cheat_Sheet", "Demo_Formulas"]
            material_types = ["summary", "cheatsheet", "formulas"]
            for page, name in enumerate(names, 1):
                (root / f"{name}.llm.md").write_text(f"<!-- PDF page {page} -->\n# Topic\nContent {page}.\n")
            client = Mock()
            client.complete.return_value = Completion(json.dumps({"chunks": [{
                "start_line": 2, "end_line": 2, "topic": "Synthetic topic", "keywords": ["synthetic"],
                "kind": "theory",
            }]}), 0, 0, "stop")
            with (patch.object(course_chunker, "COURSE_MATERIALS", root),
                  patch.object(course_chunker, "ROOT", root),
                  patch.object(course_chunker, "make_client", return_value=client) as factory,
                  redirect_stdout(StringIO())):
                self.assertEqual(course_chunker.main([*names, "--output", "Demo_All"]), 0)
            factory.assert_called_once_with(root, "course_chunker")
            prompts = [call.args[0][0]["content"] for call in client.complete.call_args_list]
            self.assertCountEqual(prompts, [f"{course_chunker.SYSTEM_PROMPT}\n{course_chunker.MATERIAL_GUIDANCE[kind]}"
                                            for kind in material_types])
            _, indexed = load_course_chunks(root, "Demo_All.chunks.jsonl")
            self.assertEqual([(row["id"], row["source"], row["page_start"]) for row, _ in indexed],
                             [(f"{name}-0001", f"{name}.llm.md", page) for page, name in enumerate(names, 1)])
            matches = retrieve_course_passages(indexed, {"q": "Synthetic topic"})["q"]
            self.assertEqual({row["source"] for row in matches}, {f"{name}.llm.md" for name in names})

    def test_chunker_resume_reuses_successful_and_empty_parts_from_failed_batch(self):
        with TemporaryDirectory() as directory:
            root = Path(directory)
            (root / "Demo_Summary.llm.md").write_text("# First\nFirst rule.\n# Second\nSecond rule.\n")
            (root / "Demo_Formulas.llm.md").write_text(
                "# Skip\nIntroductory note.\n# Third\nThird rule.\n# Fourth\nFourth rule.\n")
            args = ["Demo_Summary", "Demo_Formulas", "--output", "Demo_All"]
            output = root / "results" / "course_chunks" / "Demo_All.chunks.jsonl"
            client = Mock()
            response = Completion(json.dumps({"chunks": [{
                "start_line": 2, "end_line": 2, "topic": "Synthetic rule", "keywords": ["rule"], "kind": "theory",
            }]}), 0, 0, "stop")

            def first_run(messages):
                heading = messages[1]["content"].splitlines()[0]
                if heading == "Heading path: Second":
                    raise ClientError("Synthetic failure")
                if heading == "Heading path: Skip":
                    return Completion('{"chunks": []}', 0, 0, "stop")
                return response

            client.complete.side_effect = first_run
            errors = StringIO()
            with (patch.object(course_chunker, "COURSE_MATERIALS", root),
                  patch.object(course_chunker, "ROOT", root),
                  patch.object(course_chunker, "make_client", return_value=client),
                  redirect_stdout(StringIO()), redirect_stderr(errors)):
                self.assertEqual(course_chunker.main(args), 1)
                self.assertFalse(output.exists())
                self.assertEqual(client.complete.call_count, 4)
                self.assertIn("Markdown lines 3–5", errors.getvalue())
                self.assertIn("--resume", errors.getvalue())
                client.reset_mock()
                self.assertEqual(course_chunker.main(args), 1)
                client.complete.assert_not_called()

                client.complete.side_effect = None
                client.complete.return_value = response
                self.assertEqual(course_chunker.main([*args, "--resume"]), 0)
                headings = [call.args[0][1]["content"].splitlines()[0]
                            for call in client.complete.call_args_list]
                self.assertCountEqual(headings, ["Heading path: Second", "Heading path: Fourth"])

            _, indexed = load_course_chunks(root, output.name)
            self.assertEqual([(row["id"], row["content"]) for row, _ in indexed],
                             [("Demo_Summary-0001", "First rule."), ("Demo_Summary-0002", "Second rule."),
                              ("Demo_Formulas-0001", "Third rule."), ("Demo_Formulas-0002", "Fourth rule.")])

    def test_chunker_resume_checks_inputs_and_can_finish_publication_without_api(self):
        with TemporaryDirectory() as directory:
            root = Path(directory)
            source = root / "Demo.llm.md"
            markdown = "# Topic\nA synthetic rule.\n"
            source.write_text(markdown)
            client = Mock()
            client.complete.return_value = Completion(json.dumps({"chunks": [{
                "start_line": 2, "end_line": 2, "topic": "Rule", "keywords": ["rule"], "kind": "theory",
            }]}), 0, 0, "stop")
            errors = StringIO()
            with (patch.object(course_chunker, "COURSE_MATERIALS", root),
                  patch.object(course_chunker, "ROOT", root),
                  patch.object(course_chunker, "make_client", return_value=client) as factory,
                  redirect_stdout(StringIO()), redirect_stderr(errors)):
                with patch.object(course_chunker, "_publish_chunks", side_effect=OSError):
                    self.assertEqual(course_chunker.main(["Demo"]), 1)
                client.complete.assert_called_once()
                factory.reset_mock()

                source.write_text(markdown.replace("synthetic", "different"))
                self.assertEqual(course_chunker.main(["Demo", "--resume"]), 1)
                factory.assert_not_called()
                self.assertIn("differ from the saved progress", errors.getvalue())

                source.write_text(markdown)
                self.assertEqual(course_chunker.main(["Demo", "--resume"]), 0)
                factory.assert_not_called()
            _, indexed = load_course_chunks(root, "Demo.chunks.jsonl")
            self.assertEqual(indexed[0][0]["content"], "A synthetic rule.")

    def test_ui_and_cli_reuse_splits_and_freeze_matching_passages(self):
        with TemporaryDirectory() as directory:
            root = Path(directory).resolve()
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
            clients = {"solver": solver, "structuring": structurer}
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
                self.assertNotIn("formatter_model", run)
                self.assertNotIn("COURSE_MARKER", repr(run["solver_questions"]))
                payload = next(data(messages) for messages, _ in solver.calls
                               if data(messages)["question_id"] == "md_1_q_1")
                self.assertEqual(payload["course_passages"][0]["content"], row["content"])
                self.assertEqual(run["course_passages"]["md_1_q_1"], payload["course_passages"])

                row["content"] = "Replacement course text."
                course.write_text(json.dumps(row) + "\n", encoding="utf-8")
                retry_solver = FreeSolver()
                retry_id = app.exam_store.retry_run(run["id"], retry_solver, question_id="md_1_q_1")
                self.assertEqual(app.exam_store.run(retry_id)["course_passages"], run["course_passages"])
                self.assertIn("COURSE_MARKER", repr(retry_solver.calls))

                clients["solver"] = FreeSolver()
                with redirect_stdout(StringIO()) as stdout:
                    dispatch(Namespace(command="exam-run", exam=exam, extractor_output=source, model="",
                                       solver="baseline", course_chunks=course.name, three_solvers=False), root)
                self.assertIn("Saved run", stdout.getvalue())
                self.assertEqual(len(structurer.calls), 2)
                self.assertIn("Replacement course text.", repr(clients["solver"].calls))


class FilteredCourseContextTests(unittest.TestCase):
    setUp = separated.SeparatedDiagramPipelineTests.setUp
    record = separated.SeparatedDiagramPipelineTests.record

    def test_excluded_shared_solution_cannot_retrieve_a_course_passage(self):
        solver = FreeSolver()
        excluded = "quenchiophase excitration"
        record = self.record(separated.MARKDOWN.replace("GLOBAL_SOLUTION_SENTINEL", excluded))
        record.update(model=solver.model, requested_subquestion_policy=separated.SEPARATED_DIAGRAM_POLICY,
                      course_retrieval={"filename": "synthetic.chunks.jsonl", "sha256": "a" * 64})
        row = {"id": "synthetic", "source": "synthetic.md", "page_start": 1, "page_end": 1,
               "heading": "", "topic": excluded,
               "content": "A deliberately unrelated course passage."}
        # The topic deliberately matches words in shared text that the newer plan excludes.
        self.assertTrue(retrieve_course_passages([(row, "")], {"q": CourseQuery("Calculate.", excluded)})["q"])
        run_subquestions(self.store, record, solver, separated.Structurer(), numbered_groups=True,
                         formatter_client=Formatter(), concurrency=1, course_rows=[(row, "")],
                         image_inventory=[image_snapshot("figures/shared.png"), image_snapshot("figures/secret.png")])
        self.assertIn(excluded, record["markdown_split"]["context"])
        self.assertNotIn(excluded, record["subquestion_plan"]["shared_context"])
        self.assertTrue(solver.calls)
        self.assertTrue(all(not passages for passages in record["course_passages"].values()))
        self.assertTrue(all("course_passages" not in data(messages) for messages, _ in solver.calls))
