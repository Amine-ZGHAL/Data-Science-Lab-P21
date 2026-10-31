"""Synthetic PNGs and mocked completions only; no credentials or network."""
from contextlib import redirect_stderr, redirect_stdout
import base64
import io
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch

from PIL import Image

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
        self.cli_output_dir = self.root / "output"
        self.cli_output = self.cli_output_dir / "Exam_999.llm.md"
        self.client = Mock()
        self.client.complete.return_value = completion()
        self.factory = Mock(return_value=self.client)

    def run_extract(self, pages=None):
        return extractor.run_extraction(pages if pages is not None else [self.first],
                                        self.output, client_factory=self.factory)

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

    def test_exam_id_cli_sends_one_request_per_page_in_numeric_order(self):
        for number in range(11, 1, -1):
            # Different padding makes lexical sorting incorrect; numbers remain authoritative.
            digits = f"{number:04d}" if number == 2 else f"{number:03d}"
            Image.new("RGB", (8, 8), (number, 0, 0)).save(self.exam_pages / f"Exam_999_page_{digits}.png")
        (self.exam_pages / "notes.txt").write_text("Unrelated synthetic notes; not a page.")
        texts = [f"<!-- PDF page {number} -->\nSynthetic page." for number in range(1, 12)]
        self.client.complete.side_effect = [completion(text) for text in texts]
        with patch.object(extractor, "DEFAULT_EXAMS_DIR", self.exams), \
                patch.object(extractor, "DEFAULT_OUTPUT_DIR", self.cli_output_dir), \
                patch.object(extractor, "_default_client", self.factory), \
                redirect_stdout(io.StringIO()), redirect_stderr(io.StringIO()) as stderr:
            status = extractor.main([self.exam_id])
        self.assertEqual(status, 0)
        self.assertEqual(self.client.complete.call_count, 11)
        expected = [self.exam_page1] + [self.exam_pages / f"Exam_999_page_{number:04d}.png" if number == 2
                                      else self.exam_pages / f"Exam_999_page_{number:03d}.png" for number in range(2, 12)]
        for number, (call, path) in enumerate(zip(self.client.complete.call_args_list, expected), 1):
            messages = call.args[0]
            self.assertEqual(messages[0]["content"], extractor.SYSTEM_PROMPT)
            parts = messages[1]["content"]
            self.assertEqual(parts[1]["text"], f"PDF page {number}")
            self.assertEqual(base64.b64decode(parts[2]["image_url"]["url"].split(",")[1]), path.read_bytes())
            self.assertIsNone(call.kwargs["max_tokens"])
        self.assertEqual(self.cli_output.read_text(), "\n\n".join(texts) + "\n")
        self.assertIn("Saved PDF page 11/11", stderr.getvalue())

    def test_exam_discovery_rejects_unsafe_ids_and_missing_folders(self):
        with patch.object(extractor, "DEFAULT_EXAMS_DIR", self.exams):
            for identifier in ("", "../Exam_999", "/Exam_999", ".env", "a" * 81, None, "Missing_exam"):
                with self.subTest(identifier=identifier), self.assertRaises(extractor.ExtractionError):
                    extractor.exam_inputs(identifier)

    def test_exam_discovery_rejects_missing_duplicate_or_wrongly_named_pages(self):
        with patch.object(extractor, "DEFAULT_EXAMS_DIR", self.exams):
            for name in ("Exam_999_page_003.png", "Exam_999_page_0001.png", "Exam_999_page_000.png", "Other_exam_page_002.png"):
                extra = self.exam_pages / name
                extra.write_bytes(self.first.read_bytes())
                with self.subTest(name=name), self.assertRaises(extractor.ExtractionError):
                    extractor.exam_inputs(self.exam_id)
                extra.unlink()
            self.exam_page1.unlink()
            with self.assertRaisesRegex(extractor.ExtractionError, "no numbered PNG pages"):
                extractor.exam_inputs(self.exam_id)

    def test_exam_discovery_rejects_symlinked_folder_or_page(self):
        with patch.object(extractor, "DEFAULT_EXAMS_DIR", self.exams):
            self.exam_page1.unlink()
            self.exam_page1.symlink_to(self.first)
            with self.assertRaises(extractor.ExtractionError):
                extractor.exam_inputs(self.exam_id)
            self.exam_page1.unlink()
            self.exam_pages.rmdir()
            self.exam_pages.symlink_to(self.root, target_is_directory=True)
            with self.assertRaises(extractor.ExtractionError):
                extractor.exam_inputs(self.exam_id)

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
