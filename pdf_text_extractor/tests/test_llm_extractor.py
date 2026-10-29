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
        self.root = Path(self.directory.name)
        self.first = self.root / "page_10.png"
        self.second = self.root / "page_2.png"
        Image.new("RGB", (8, 8), "white").save(self.first)
        Image.new("RGB", (8, 8), "blue").save(self.second)
        self.output = self.root / "result.md"
        self.client = Mock()
        self.client.complete.return_value = completion()
        self.factory = Mock(return_value=self.client)

    def run_extract(self, pages=None):
        return extractor.run_extraction(pages if pages is not None else [self.first],
                                        self.output, client_factory=self.factory)

    def test_all_pages_in_one_request_in_supplied_order_with_inline_pixels(self):
        text = ("<!-- PDF page 1 -->\nInvented question with $x=2$.\n"
                "> **Figure description:** A labelled triangle.\n"
                "<!-- PDF page 2 -->\n[BLANK PAGE]")
        self.client.complete.return_value = completion(text)
        self.assertEqual(self.run_extract([self.first, self.second]), text + "\n")
        self.client.complete.assert_called_once()
        messages = self.client.complete.call_args.args[0]
        self.assertIsNone(self.client.complete.call_args.kwargs["max_tokens"])
        self.assertEqual(messages[0]["content"], extractor.SYSTEM_PROMPT)
        content = messages[1]["content"]
        self.assertEqual([content[index]["text"] for index in (1, 3)], ["PDF page 1", "PDF page 2"])
        for part, path in zip((content[2], content[4]), (self.first, self.second)):
            self.assertEqual(part["type"], "image_url")
            self.assertEqual(base64.b64decode(part["image_url"]["url"].split(",")[1]), path.read_bytes())
        self.assertNotIn(str(self.root), str(messages))
        self.assertEqual(self.output.read_text(), text + "\n")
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

    def test_request_size_rejected_before_credentials_or_api(self):
        with patch.object(extractor, "MAX_REQUEST_BYTES", 4096):
            with self.assertRaisesRegex(extractor.ExtractionError, "request limit"):
                self.run_extract()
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
        for text in ("<!-- PDF page 1 -->\nOnly one page.",
                     "<!-- PDF page 2 -->\nTwo.\n<!-- PDF page 1 -->\nOne.",
                     "<!-- PDF page 1 -->\n<!-- PDF page 2 -->\nTwo."):
            self.client.complete.return_value = completion(text)
            with self.assertRaises(extractor.ExtractionError):
                self.run_extract([self.first, self.second])
            self.assertFalse(self.output.exists())

    def test_outer_markdown_fence_removed(self):
        text = "<!-- PDF page 1 -->\nInvented exam."
        self.client.complete.return_value = completion("```markdown\n" + text + "\n```")
        self.assertEqual(self.run_extract(), text + "\n")

    def test_oversized_markdown_not_saved(self):
        with patch.object(extractor, "MAX_MARKDOWN_BYTES", 1):
            with self.assertRaises(extractor.ExtractionError):
                self.run_extract()
        self.assertFalse(self.output.exists())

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
        with patch.object(extractor, "_default_client", self.factory), redirect_stdout(io.StringIO()) as stdout:
            status = extractor.main([str(self.first), "-o", str(self.output)])
        self.assertEqual(status, 0)
        self.assertNotIn("Invented question", stdout.getvalue())

    def test_cli_suppresses_unexpected_errors(self):
        with patch.object(extractor, "run_extraction", side_effect=RuntimeError("PRIVATE-SENTINEL")), \
                redirect_stderr(io.StringIO()) as stderr:
            status = extractor.main([str(self.first), "-o", str(self.output)])
        self.assertEqual(status, 1)
        self.assertNotIn("PRIVATE-SENTINEL", stderr.getvalue())


if __name__ == "__main__":
    unittest.main()
