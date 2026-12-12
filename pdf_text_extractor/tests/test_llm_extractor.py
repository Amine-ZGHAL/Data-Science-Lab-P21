"""Synthetic PNGs and mocked completions only; no credentials or network."""
from contextlib import redirect_stderr, redirect_stdout
import base64
import io
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
import threading
from unittest.mock import Mock, patch

from PIL import Image

import course_summary_extractor as course_extractor
import llm_extractor as extractor


def completion(text="<!-- PDF page 1 -->\nInvented question.", finish="stop"):
    return SimpleNamespace(content=text, finish_reason=finish)


class LLMExtractorTests(unittest.TestCase):
    def setUp(self):
        self.directory = TemporaryDirectory()
        self.addCleanup(self.directory.cleanup)
        self.root = Path(self.directory.name).resolve()
        self.first = self.root / "page_10.png"
        self.second = self.root / "page_2.png"
        Image.new("RGB", (8, 8), "white").save(self.first)
        Image.new("RGB", (8, 8), "blue").save(self.second)
        self.output = self.root / "result.md"
        self.exam_id = "Exam_999"
        self.exams = self.root / "exams"
        self.exam_pages = self.exams / "Exam_999_png"
        self.exam_pages.mkdir(parents=True)
        self.exam_page1 = self.exam_pages / "Exam_999_page_001.png"
        self.exam_page1.write_bytes(self.first.read_bytes())
        self.pdf = self.exams / "Exam_999.pdf"
        Image.new("RGB", (8, 8), "white").save(self.pdf, "PDF")
        self.cli_output_dir = self.root / "output"
        self.cli_output = self.cli_output_dir / "Exam_999.llm.md"
        self.client = Mock()
        self.client.complete.return_value = completion()
        self.factory = Mock(return_value=self.client)

    def run_extract(self, pages=None):
        return extractor.run_extraction(pages if pages is not None else [self.first],
                                        self.output, client_factory=self.factory, workers=1)

    def test_course_extractor_uses_document_guidance_with_shared_page_extraction(self):
        for stem, flags, kind in (
            ("Demo Summary", [], "summary"),
            ("Demo Cheat Sheet", [], "cheatsheet"),
            ("Demo Formulas", [], "formulas"),
            ("Demo Reference", ["--material-type", "formulas"], "formulas"),
        ):
            with (
                self.subTest(stem=stem),
                patch.object(course_extractor, "COURSE_MATERIALS_DIR", self.root),
                patch.object(course_extractor, "_default_client", return_value=self.client) as factory,
                patch.object(course_extractor, "render_pdf", return_value=[self.first]) as render,
                redirect_stdout(io.StringIO()),
                redirect_stderr(io.StringIO()),
            ):
                self.assertEqual(course_extractor.main([stem, *flags]), 0)
                factory.assert_called_once_with(role="course_extractor")
                self.assertEqual(render.call_args.args[0], self.root / f"{stem}.pdf")
                prompt = self.client.complete.call_args.args[0][0]["content"]
                self.assertTrue(prompt.endswith(course_extractor.MATERIAL_GUIDANCE[kind]))
                self.assertEqual((self.root / f"{stem}.llm.md").read_text(), completion().content + "\n")

    def test_one_request_per_page_and_each_page_saved_before_the_next_request(self):
        texts = ["<!-- PDF page 1 -->\nInvented question with $x=2$.\n> **Figure description:** A labelled triangle.",
                 "<!-- PDF page 2 -->\n[BLANK PAGE]"]
        responses = iter([completion(text) for text in texts])
        def complete(messages, max_tokens):
            if len(self.client.complete.call_args_list) == 2:
                self.assertEqual(self.output.read_text(), texts[0] + "\n")
                self.assertNotIn("Invented question", str(messages))
            return next(responses)
        self.client.complete.side_effect = complete
        expected = "\n\n".join(texts) + "\n"
        self.assertEqual(self.run_extract([self.first, self.second]), expected)
        self.assertEqual(self.client.complete.call_count, 2)
        for number, (call, path) in enumerate(zip(self.client.complete.call_args_list, (self.first, self.second)), 1):
            messages = call.args[0]
            self.assertIsNone(call.kwargs["max_tokens"])
            self.assertEqual(messages[0]["content"], extractor.SYSTEM_PROMPT)
            self.assertEqual([part["role"] for part in messages], ["system", "user"])
            content = messages[1]["content"]
            self.assertEqual([part["type"] for part in content], ["text", "text", "image_url"])
            self.assertEqual(content[1]["text"], f"PDF page {number}")
            self.assertIn(f"<!-- PDF page {number} -->", content[0]["text"])
            self.assertEqual(base64.b64decode(content[2]["image_url"]["url"].split(",")[1]), path.read_bytes())
            self.assertNotIn(str(self.root), str(messages))
        self.assertEqual(self.output.read_text(), expected)
        self.assertEqual(self.output.stat().st_mode & 0o777, 0o600)

    def test_four_concurrent_requests_save_out_of_order_responses_in_order(self):
        barrier = threading.Barrier(4)
        later_finished = threading.Event()
        paths = []
        for number in range(8):
            path = self.root / f"parallel_{number}.png"
            path.write_bytes(self.first.read_bytes())
            paths.append(path)
        def complete(messages, **kwargs):
            number = int(messages[1]["content"][1]["text"].split()[-1])
            if number <= 4:
                barrier.wait(timeout=5)
                if number == 1:
                    self.assertTrue(later_finished.wait(timeout=5))
                    self.assertFalse(self.output.exists())
                else:
                    later_finished.set()
            return completion(f"<!-- PDF page {number} -->\nSynthetic page.")
        self.client.complete.side_effect = complete
        result = extractor.run_extraction(paths, self.output, client_factory=self.factory)
        expected = "\n\n".join(f"<!-- PDF page {n} -->\nSynthetic page." for n in range(1, 9)) + "\n"
        self.assertEqual(result, expected)
        self.assertEqual(self.output.read_text(), expected)
        self.assertEqual(self.client.complete.call_count, 8)

    def test_parallel_invalid_page_preserves_valid_prefix(self):
        def complete(messages, **kwargs):
            number = int(messages[1]["content"][1]["text"].split()[-1])
            return completion(f"<!-- PDF page {number} -->\nSynthetic page.",
                              finish="length" if number == 2 else "stop")
        self.client.complete.side_effect = complete
        paths = []
        for number in range(8):
            path = self.root / f"failure_{number}.png"
            path.write_bytes(self.first.read_bytes())
            paths.append(path)
        with self.assertRaisesRegex(extractor.ExtractionError, "PDF page 2:.*1 completed page"):
            extractor.run_extraction(paths, self.output, client_factory=self.factory)
        self.assertEqual(self.output.read_text(), "<!-- PDF page 1 -->\nSynthetic page.\n")
        self.assertLessEqual(self.client.complete.call_count, 5)

    def test_cli_resumes_after_api_failure_with_four_parallel_requests(self):
        images = [Image.new("RGB", (8, 8), (number * 20, 0, 0)) for number in range(1, 9)]
        images[0].save(self.pdf, "PDF", save_all=True, append_images=images[1:])
        texts = [f"<!-- PDF page {number} -->\nSynthetic page {number}." for number in range(1, 9)]
        initial_workers = threading.Barrier(4)
        later_response = threading.Event()
        resumed_workers = threading.Barrier(4)

        def complete(messages, **kwargs):
            number = int(messages[1]["content"][1]["text"].split()[-1])
            if number <= 4:
                initial_workers.wait(timeout=5)
            if number == 3:
                self.assertTrue(later_response.wait(timeout=5))
                raise RuntimeError("Synthetic API failure")
            if number == 4:
                later_response.set()
            return completion(texts[number - 1])

        def resume_complete(messages, **kwargs):
            number = int(messages[1]["content"][1]["text"].split()[-1])
            if 3 <= number <= 6:
                resumed_workers.wait(timeout=5)
            return completion(texts[number - 1])

        with patch.object(extractor, "DEFAULT_EXAMS_DIR", self.exams), \
                patch.object(extractor, "DEFAULT_OUTPUT_DIR", self.cli_output_dir), \
                patch.object(extractor, "_default_client", self.factory), \
                redirect_stdout(io.StringIO()), redirect_stderr(io.StringIO()) as stderr:
            self.client.complete.side_effect = complete
            self.assertEqual(extractor.main([self.exam_id]), 1)
            self.assertIn("PDF page 3:", stderr.getvalue())
            self.assertIn("Re-run with --resume", stderr.getvalue())
            self.assertEqual(self.cli_output.read_text(), "\n\n".join(texts[:2]) + "\n")

            self.client.complete.reset_mock()
            self.client.complete.side_effect = resume_complete
            self.assertEqual(extractor.main([self.exam_id, "--resume"]), 0)

        requested = [int(call.args[0][1]["content"][1]["text"].split()[-1])
                     for call in self.client.complete.call_args_list]
        self.assertEqual(sorted(requested), list(range(3, 9)))
        self.assertEqual(self.cli_output.read_text(), "\n\n".join(texts) + "\n")
        self.assertIn("Resuming at PDF page 3/8", stderr.getvalue())

    def test_resume_rejects_invalid_saved_markdown_without_client(self):
        for saved in (b"", b"<!-- PDF page 1 -->\n", b"<!-- PDF page 1 -->\nUnterminated.",
                      b"<!-- PDF page 1 -->\nOne.\n\n<!-- PDF page 3 -->\nThree.\n",
                      b"<!-- PDF page 1 -->\nOne.\n\n<!-- PDF page 1 -->\nDuplicate.\n",
                      b"<!-- PDF page 1 -->\nOne.\n\n<!-- PDF page 2 -->\nTwo.\n\n<!-- PDF page 3 -->\nExtra.\n",
                      b"<!-- PDF page 1 -->\n\xff\n"):
            with self.subTest(saved=saved):
                self.output.write_bytes(saved)
                with self.assertRaisesRegex(extractor.ExtractionError, "Cannot resume"):
                    extractor.run_extraction([self.first, self.second], self.output,
                                             client_factory=self.factory, resume=True)
                self.assertEqual(self.output.read_bytes(), saved)
        self.factory.assert_not_called()

    def test_resume_starts_from_one_if_no_file_and_skips_complete_file(self):
        expected = completion().content + "\n"
        self.assertEqual(extractor.run_extraction([self.first], self.output,
                                                  client_factory=self.factory, resume=True), expected)
        self.assertEqual(extractor.run_extraction([self.first], self.output,
                                                  client_factory=self.factory, resume=True), expected)
        self.factory.assert_called_once()
        self.client.complete.assert_called_once()
        self.assertEqual(self.output.read_text(), expected)

    def test_resume_cannot_append_while_another_extraction_is_writing(self):
        resume_factory = Mock()

        def complete(messages, **kwargs):
            number = int(messages[1]["content"][1]["text"].split()[-1])
            if number == 1:
                return completion()
            with self.assertRaisesRegex(extractor.ExtractionError, "Another extraction"):
                extractor.run_extraction([self.first, self.second], self.output,
                                         client_factory=resume_factory, resume=True)
            return completion("<!-- PDF page 2 -->\nSecond page.")

        self.client.complete.side_effect = complete
        self.run_extract([self.first, self.second])
        resume_factory.assert_not_called()

    def test_resume_leaves_existing_pages_intact_if_append_fails(self):
        saved = completion().content + "\n"
        self.output.write_text(saved)
        self.client.complete.return_value = completion("<!-- PDF page 2 -->\nSecond page.")
        real_write = extractor.os.write

        def fail_write(fd, raw):
            real_write(fd, raw[:10])
            raise OSError("Synthetic partial write")

        with patch.object(extractor.os, "write", side_effect=fail_write):
            with self.assertRaisesRegex(extractor.ExtractionError, "PDF page 2:.*1 completed page"):
                extractor.run_extraction([self.first, self.second], self.output,
                                         client_factory=self.factory, resume=True)
        self.assertEqual(self.output.read_text(), saved)

    def test_default_factory_selects_extractor_role_without_loading_credentials(self):
        with patch("eth_harness.__main__.make_client", return_value=self.client) as make_client:
            self.assertIs(extractor._default_client(), self.client)
        make_client.assert_called_once_with(
            Path(extractor.__file__).resolve().parent.parent / "eth_agent_harness", "extractor")

    def test_invalid_inputs_fail_before_client_creation(self):
        invalid = self.root / "invalid.png"
        invalid.write_bytes(b"not a PNG")
        jpeg_name = self.root / "page.jpg"
        jpeg_name.write_bytes(self.first.read_bytes())
        directory = self.root / "directory.png"
        directory.mkdir()
        for pages in ([], [self.first, self.first], [invalid], [jpeg_name],
                      [directory], [self.root / "missing.png"]):
            with self.subTest(pages=[path.name for path in pages]):
                with self.assertRaises(extractor.ExtractionError):
                    self.run_extract(pages)
        self.factory.assert_not_called()
        self.assertFalse(self.output.exists())

    def test_symlinked_input_or_output_parent_is_rejected_before_client(self):
        link = self.root / "link.png"
        link.symlink_to(self.first)
        with self.assertRaises(extractor.ExtractionError):
            self.run_extract([link])
        directory_link = self.root / "linked-directory"
        directory_link.symlink_to(self.root, target_is_directory=True)
        self.output = directory_link / "result.md"
        with self.assertRaises(extractor.ExtractionError):
            self.run_extract()
        self.factory.assert_not_called()

    def test_existing_destination_is_preserved_without_client(self):
        self.output.write_text("existing synthetic content")
        with self.assertRaises(extractor.ExtractionError):
            self.run_extract()
        self.assertEqual(self.output.read_text(), "existing synthetic content")
        self.factory.assert_not_called()

    def test_invalid_output_suffix_or_parent_fails_without_client(self):
        for output in (self.root / "result.txt", self.first / "result.md"):
            self.output = output
            with self.assertRaises(extractor.ExtractionError):
                self.run_extract()
        self.factory.assert_not_called()

    def test_page_request_can_exceed_former_request_size_cap(self):
        # Page decoding is covered separately; exercise only request construction.
        messages = extractor._messages(b"x" * (25 * 1024 * 1024), 2)
        images = [part for part in messages[1]["content"] if part["type"] == "image_url"]
        self.assertEqual(len(images), 1)
        self.assertGreater(sum(len(part["image_url"]["url"]) for part in images), 32 * 1024 * 1024)
        self.assertEqual(messages[1]["content"][1]["text"], "PDF page 2")
        self.factory.assert_not_called()

    def test_page_byte_limit_rejected_before_client(self):
        with patch.object(extractor, "MAX_IMAGE_BYTES", 1):
            with self.assertRaises(extractor.ExtractionError):
                self.run_extract()
        self.factory.assert_not_called()

    def test_api_failure_is_sanitized_and_not_retried(self):
        self.client.complete.side_effect = RuntimeError("PRIVATE-PROVIDER-SENTINEL")
        with self.assertRaises(extractor.ExtractionError) as caught:
            self.run_extract()
        self.assertNotIn("PRIVATE-PROVIDER-SENTINEL", str(caught.exception))
        self.client.complete.assert_called_once()
        self.assertFalse(self.output.exists())

    def test_truncated_or_invalid_responses_are_not_saved(self):
        responses = [completion(finish="length"), completion(""), completion(None),
                     completion("<!-- PDF page 1 -->\n\x00"),
                     completion("<!-- PDF page 1 -->\n\ud800"),
                     completion("No page marker."), completion("<!-- PDF page 2 -->\nWrong page."),
                     completion("<!-- PDF page 1 -->\n"),
                     completion("<!-- PDF page 1 -->\nText.\n<!-- PDF page 1 -->\nDuplicate.")]
        for response in responses:
            self.client.complete.return_value = response
            with self.subTest(response=responses.index(response)):
                with self.assertRaises(extractor.ExtractionError):
                    self.run_extract()
                self.assertFalse(self.output.exists())

    def test_missing_reordered_or_empty_page_sections_are_rejected(self):
        for text in ("Introductory prose.\n<!-- PDF page 1 -->\nText.",
                     "<!-- PDF page 2 -->\nTwo.\n<!-- PDF page 1 -->\nOne.",
                     "<!-- PDF page 1 -->\n<!-- PDF page 2 -->\nTwo."):
            self.client.complete.return_value = completion(text)
            with self.assertRaises(extractor.ExtractionError):
                self.run_extract([self.first, self.second])
            self.assertFalse(self.output.exists())

    def test_later_api_failure_keeps_completed_pages_and_stops_without_retry(self):
        self.client.complete.side_effect = [completion(), RuntimeError("PRIVATE-PROVIDER-SENTINEL")]
        with self.assertRaisesRegex(extractor.ExtractionError, "PDF page 2:.*1 completed page") as error:
            self.run_extract([self.first, self.second])
        self.assertNotIn("PRIVATE-PROVIDER-SENTINEL", str(error.exception))
        self.assertEqual(self.client.complete.call_count, 2)
        self.assertEqual(self.output.read_text(), completion().content + "\n")

    def test_second_page_cannot_reset_its_marker_to_one_or_be_truncated(self):
        for response in (completion(), completion("<!-- PDF page 2 -->\nPartial.", finish="length")):
            self.client.complete.side_effect = [completion(), response]
            with self.assertRaisesRegex(extractor.ExtractionError, "PDF page 2:"):
                self.run_extract([self.first, self.second])
            self.assertEqual(self.output.read_text(), completion().content + "\n")
            self.output.unlink()

    def test_interrupting_a_later_request_keeps_completed_pages(self):
        self.client.complete.side_effect = [completion(), KeyboardInterrupt()]
        with self.assertRaises(KeyboardInterrupt):
            self.run_extract([self.first, self.second])
        self.assertEqual(self.output.read_text(), completion().content + "\n")
        self.assertEqual(self.client.complete.call_count, 2)

    def test_invalid_later_input_fails_before_any_client_or_request(self):
        self.second.write_bytes(b"not a PNG")
        with self.assertRaises(extractor.ExtractionError):
            self.run_extract([self.first, self.second])
        self.factory.assert_not_called()
        self.assertFalse(self.output.exists())

    def test_changed_page_after_validation_is_rejected_without_request(self):
        def factory():
            Image.new("RGB", (8, 8), "green").save(self.first)
            return self.client
        self.factory.side_effect = factory
        with self.assertRaisesRegex(extractor.ExtractionError, "changed after validation"):
            self.run_extract()
        self.client.complete.assert_not_called()

    def test_failed_later_write_rolls_back_to_last_complete_page(self):
        self.client.complete.side_effect = [completion(), completion("<!-- PDF page 2 -->\nSecond page.")]
        real_write = extractor.os.write
        attempts = 0
        def fail_second_write(fd, raw):
            nonlocal attempts
            attempts += 1
            if attempts == 2:
                real_write(fd, raw[:5])
                raise OSError("Synthetic partial write")
            return real_write(fd, raw)
        with patch.object(extractor.os, "write", side_effect=fail_second_write):
            with self.assertRaisesRegex(extractor.ExtractionError, "1 completed page"):
                self.run_extract([self.first, self.second])
        self.assertEqual(self.output.read_text(), completion().content + "\n")

    def test_combined_markdown_can_exceed_former_eight_mib_cap(self):
        first = completion("<!-- PDF page 1 -->\n" + "a" * (4 * 1024 * 1024))
        second = completion("<!-- PDF page 2 -->\n" + "b" * (4 * 1024 * 1024))
        self.client.complete.side_effect = [first, second]
        expected = first.content + "\n\n" + second.content + "\n"
        self.assertGreater(len(expected.encode("utf-8")), 8 * 1024 * 1024)
        self.assertEqual(self.run_extract([self.first, self.second]), expected)
        self.assertEqual(self.output.read_text(), expected)
        self.assertEqual(self.client.complete.call_count, 2)

    def test_outer_markdown_fence_removed(self):
        text = "<!-- PDF page 1 -->\nInvented exam."
        self.client.complete.return_value = completion("```markdown\n" + text + "\n```")
        self.assertEqual(self.run_extract(), text + "\n")

    def test_generated_markdown_can_exceed_former_eight_mib_cap(self):
        text = "<!-- PDF page 1 -->\n" + "x" * (8 * 1024 * 1024 + 1)
        self.client.complete.return_value = completion(text)
        self.assertEqual(self.run_extract(), text + "\n")
        self.assertEqual(self.output.read_text(), text + "\n")
        self.client.complete.assert_called_once()

    def test_file_created_during_request_is_not_overwritten(self):
        def competing_writer(*args, **kwargs):
            self.output.write_text("other writer")
            return completion()
        self.client.complete.side_effect = competing_writer
        with self.assertRaises(extractor.ExtractionError):
            self.run_extract()
        self.assertEqual(self.output.read_text(), "other writer")

    def test_write_failure_removes_only_new_output(self):
        with patch.object(extractor.os, "fsync", side_effect=OSError("synthetic disk failure")):
            with self.assertRaises(extractor.ExtractionError):
                self.run_extract()
        self.assertFalse(self.output.exists())

    def test_new_output_parent_is_created(self):
        self.output = self.root / "new" / "nested" / "exam.md"
        self.run_extract()
        self.assertTrue(self.output.is_file())

    def test_help_does_not_construct_client(self):
        with patch.object(extractor, "_default_client") as factory, redirect_stdout(io.StringIO()):
            with self.assertRaises(SystemExit) as caught:
                extractor.main(["--help"])
        self.assertEqual(caught.exception.code, 0)
        factory.assert_not_called()

    def test_cli_success_does_not_print_source_or_response(self):
        with patch.object(extractor, "DEFAULT_EXAMS_DIR", self.exams), \
                patch.object(extractor, "DEFAULT_OUTPUT_DIR", self.cli_output_dir), \
                patch.object(extractor, "_default_client", self.factory), \
                redirect_stdout(io.StringIO()) as stdout, redirect_stderr(io.StringIO()):
            status = extractor.main([self.exam_id])
        self.assertEqual(status, 0)
        self.assertNotIn("Invented question", stdout.getvalue())
        self.assertIn(str(self.cli_output), stdout.getvalue())
        self.assertEqual(self.cli_output.read_text(), completion().content + "\n")

    def test_cli_resolves_internal_temporary_directory_alias_before_rendering(self):
        rendered = self.root / "rendered"
        rendered.mkdir()
        alias = self.root / "temporary-alias"
        alias.symlink_to(rendered, target_is_directory=True)
        with patch.object(extractor, "DEFAULT_EXAMS_DIR", self.exams), \
                patch.object(extractor, "DEFAULT_OUTPUT_DIR", self.cli_output_dir), \
                patch.object(extractor, "_default_client", self.factory), \
                patch.object(extractor, "TemporaryDirectory") as temporary, \
                patch.object(extractor, "render_pdf", wraps=extractor.render_pdf) as render, \
                redirect_stdout(io.StringIO()), redirect_stderr(io.StringIO()):
            temporary.return_value.__enter__.return_value = str(alias)
            status = extractor.main([self.exam_id])
        self.assertEqual(status, 0)
        render.assert_called_once_with(self.pdf, rendered)
        self.assertEqual(self.cli_output.read_text(), completion().content + "\n")

    def test_exam_id_cli_sends_one_request_per_page_in_numeric_order(self):
        images = [Image.new("RGB", (8, 8), (number * 20, 0, 0)) for number in range(1, 12)]
        images[0].save(self.pdf, "PDF", save_all=True, append_images=images[1:])
        texts = [f"<!-- PDF page {number} -->\nSynthetic page." for number in range(1, 12)]
        self.client.complete.side_effect = lambda messages, **kwargs: completion(texts[int(messages[1]["content"][1]["text"].split()[-1]) - 1])
        with patch.object(extractor, "DEFAULT_EXAMS_DIR", self.exams), \
                patch.object(extractor, "DEFAULT_OUTPUT_DIR", self.cli_output_dir), \
                patch.object(extractor, "_default_client", self.factory), \
                redirect_stdout(io.StringIO()), redirect_stderr(io.StringIO()) as stderr:
            status = extractor.main([self.exam_id])
        self.assertEqual(status, 0)
        self.assertEqual(self.client.complete.call_count, 11)
        calls = sorted(self.client.complete.call_args_list, key=lambda call: int(call.args[0][1]["content"][1]["text"].split()[-1]))
        for number, call in enumerate(calls, 1):
            messages = call.args[0]
            self.assertEqual(messages[0]["content"], extractor.SYSTEM_PROMPT)
            parts = messages[1]["content"]
            self.assertEqual(parts[1]["text"], f"PDF page {number}")
            extractor.validate_png(base64.b64decode(parts[2]["image_url"]["url"].split(",")[1]))
            self.assertIsNone(call.kwargs["max_tokens"])
        self.assertEqual(self.cli_output.read_text(), "\n\n".join(texts) + "\n")
        self.assertIn("Saved PDF page 11/11", stderr.getvalue())

    def test_exam_discovery_rejects_unsafe_ids_and_missing_folders(self):
        with patch.object(extractor, "DEFAULT_EXAMS_DIR", self.exams):
            for identifier in ("", "../Exam_999", "/Exam_999", ".env", "a" * 81, None, "Missing_exam"):
                with self.subTest(identifier=identifier), self.assertRaises(extractor.ExtractionError):
                    extractor.exam_inputs(identifier)

    def test_invalid_pdf_fails_before_client(self):
        self.pdf.write_bytes(b"%PDF-invalid synthetic file")
        with patch.object(extractor, "DEFAULT_EXAMS_DIR", self.exams), \
                patch.object(extractor, "DEFAULT_OUTPUT_DIR", self.cli_output_dir), \
                patch.object(extractor, "_default_client", self.factory), redirect_stderr(io.StringIO()):
            self.assertEqual(extractor.main([self.exam_id]), 1)
        self.factory.assert_not_called()
        self.assertFalse(self.cli_output.exists())

    def test_exam_discovery_rejects_symlinked_pdf(self):
        self.pdf.unlink()
        self.pdf.symlink_to(self.first)
        with patch.object(extractor, "DEFAULT_EXAMS_DIR", self.exams):
            with self.assertRaises(extractor.ExtractionError):
                extractor.exam_inputs(self.exam_id)

    def test_temporary_pages_are_removed_after_request_failure(self):
        paths = []
        original = extractor.render_pdf
        def render(source, directory):
            pages = original(source, directory)
            paths.extend(pages)
            return pages
        self.client.complete.side_effect = RuntimeError("synthetic failure")
        with patch.object(extractor, "DEFAULT_EXAMS_DIR", self.exams), \
                patch.object(extractor, "DEFAULT_OUTPUT_DIR", self.cli_output_dir), \
                patch.object(extractor, "render_pdf", side_effect=render), \
                patch.object(extractor, "_default_client", self.factory), redirect_stderr(io.StringIO()):
            self.assertEqual(extractor.main([self.exam_id]), 1)
        self.assertTrue(paths)
        self.assertTrue(all(not path.parent.exists() for path in paths))

    def test_exam_id_cli_preserves_existing_output_without_client(self):
        self.cli_output_dir.mkdir()
        self.cli_output.write_text("existing synthetic export")
        with patch.object(extractor, "DEFAULT_EXAMS_DIR", self.exams), \
                patch.object(extractor, "DEFAULT_OUTPUT_DIR", self.cli_output_dir), \
                patch.object(extractor, "_default_client", self.factory), redirect_stderr(io.StringIO()):
            self.assertEqual(extractor.main([self.exam_id]), 1)
        self.factory.assert_not_called()
        self.assertEqual(self.cli_output.read_text(), "existing synthetic export")

    def test_cli_suppresses_unexpected_errors(self):
        with patch.object(extractor, "DEFAULT_EXAMS_DIR", self.exams), \
                patch.object(extractor, "run_extraction", side_effect=RuntimeError("PRIVATE-SENTINEL")), \
                redirect_stderr(io.StringIO()) as stderr:
            status = extractor.main([self.exam_id])
        self.assertEqual(status, 1)
        self.assertNotIn("PRIVATE-SENTINEL", stderr.getvalue())


if __name__ == "__main__":
    unittest.main()
