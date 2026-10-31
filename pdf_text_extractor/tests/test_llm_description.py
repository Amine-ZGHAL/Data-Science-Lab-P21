"""Invented Paddle inventories and PNG crops only; no credentials or network."""
from contextlib import redirect_stderr, redirect_stdout
from copy import deepcopy
import base64
import hashlib
import io
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch

from PIL import Image

import llm_description as describer
from diagram_assets import Figure


def completion(description="Synthetic figure.", *, finish="stop"):
    return SimpleNamespace(content=description, finish_reason=finish)


class DescriptionTests(unittest.TestCase):
    def setUp(self):
        temporary = TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.root = Path(temporary.name).resolve()
        self.exam_id = "Exam_999"
        self.source = self.root / "Exam_999.paddle.md"
        self.sidecar = self.root / "Exam_999.paddle.images.json"
        self.output = self.root / "Exam_999.paddle.llm.md"
        self.assets = self.root / "Exam_999.paddle.assets"
        self.assets.mkdir()
        self.entries, self.links, self.pngs = [], [], []
        for identifier, page, color in (("page_0003_figure_0001", 3, "red"),
                                         ("page_0003_figure_0002", 3, "green"),
                                         ("page_0010_figure_0001", 10, "blue")):
            path = f"Exam_999.paddle.assets/{identifier}.png"
            Image.new("RGB", (9, 7), color).save(self.root / path)
            self.entries.append({"id": identifier, "path": path, "source_page": page})
            self.links.append(f"![Figure {identifier}: invented caption]({path})")
            self.pngs.append((self.root / path).read_bytes())
        self.markdown = ("<!-- Synthetic Paddle header -->\r\n"
                         "<!-- PDF page 1 -->\r\nKeep $x=2$ and <table><tr><td>OCR</td></tr></table>.\r\n"
                         "<!-- PDF page 3 -->\r\n" + self.links[0] + " <!-- FIGURE page_0003_figure_0001; PDF page 3 -->\r\n"
                         + self.links[1] + " <!-- FIGURE page_0003_figure_0002; PDF page 3 -->\r\n"
                         "Repeated reference: " + self.links[0] + "\r\n"
                         "<!-- PDF page 10 -->\r\n" + self.links[2] + " <!-- FIGURE page_0010_figure_0001; PDF page 10 -->\r\nEnd.\r\n")
        self.save_source()
        self.client = Mock()
        self.client.complete.side_effect = [completion(text)
                                            for text in ("Red triangle.", "Green line.", "Blue circle.")]
        self.factory = Mock(return_value=self.client)
        for target in ("eth_harness.__main__.load_env", "eth_harness.storage.load_env",
                       "eth_harness.client.http.client.HTTPSConnection"):
            guard = patch(target, side_effect=AssertionError("No credentials or network"))
            guard.start()
            self.addCleanup(guard.stop)

    def save_source(self):
        self.source.write_bytes(self.markdown.encode())
        # Deliberately reverse inventory order: placement comes from the Markdown.
        self.inventory = {"schema_version": 1, "markdown_sha256": hashlib.sha256(self.markdown.encode()).hexdigest(),
                          "images": list(reversed(self.entries))}
        self.save_inventory()

    def save_inventory(self):
        self.sidecar.write_text(json.dumps(self.inventory))

    def run_description(self, **options):
        return describer.run_description(self.exam_id, output_dir=self.root,
                                         client_factory=self.factory, **options)

    def test_id_finds_inventory_and_one_request_per_crop_preserves_other_text(self):
        source_bytes, inventory_bytes = self.source.read_bytes(), self.sidecar.read_bytes()
        progress = []
        actual = self.run_description(progress=progress.append)
        expected = self.markdown
        for link, description in zip(self.links, ("Red triangle.", "Green line.", "Blue circle.")):
            expected = expected.replace(link, "> **Figure description:** " + description)
        self.assertEqual(actual, expected)
        self.assertEqual(self.output.read_bytes(), expected.encode())
        self.assertEqual(self.output.stat().st_mode & 0o777, 0o600)
        self.assertEqual(self.source.read_bytes(), source_bytes)
        self.assertEqual(self.sidecar.read_bytes(), inventory_bytes)
        self.assertEqual(self.client.complete.call_count, 3)  # Includes two images on page 3, not a request per page.
        self.assertEqual(len(progress), 3)
        self.factory.assert_called_once_with()
        for call, entry, png in zip(self.client.complete.call_args_list, self.entries, self.pngs):
            messages = call.args[0]
            self.assertEqual([item["role"] for item in messages], ["system", "user"])
            parts = messages[1]["content"]
            self.assertIn(entry["id"], parts[0]["text"])
            self.assertIn(f"PDF page {entry['source_page']}", parts[0]["text"])
            self.assertEqual(json.loads(parts[1]["text"]), {"target_image": entry, "exam_markdown": self.markdown})
            self.assertEqual([part["type"] for part in parts], ["text", "text", "image_url"])
            self.assertEqual(base64.b64decode(parts[2]["image_url"]["url"].split(",")[1]), png)
            self.assertIsNone(call.kwargs["max_tokens"])
            self.assertNotIn(str(self.root), str(messages))

    def test_unsafe_exam_ids_cannot_choose_arbitrary_paths(self):
        for identifier in ("", "../Exam_999", "/Exam_999", ".env", "Exam/999", "a" * 81, None):
            with self.subTest(identifier=identifier), self.assertRaises(describer.DescriptionError):
                describer.run_description(identifier, output_dir=self.root, client_factory=self.factory)
        self.factory.assert_not_called()

    def test_missing_source_or_inventory_fails_before_client(self):
        self.sidecar.unlink()
        with self.assertRaisesRegex(describer.DescriptionError, "inventory is missing"):
            self.run_description()
        self.source.unlink()
        with self.assertRaises(describer.DescriptionError):
            self.run_description()
        self.factory.assert_not_called()

    def test_stale_hash_or_bad_inventory_is_rejected_before_client(self):
        variants = [{**self.inventory, "markdown_sha256": "0" * 64},
                    {**self.inventory, "images": self.inventory["images"] * 2},
                    {**self.inventory, "schema_version": 2}]
        for value in variants:
            self.sidecar.write_text(json.dumps(value))
            with self.assertRaises(describer.DescriptionError):
                self.run_description()
        self.sidecar.write_text("not JSON")
        with self.assertRaises(describer.DescriptionError):
            self.run_description()
        self.factory.assert_not_called()

    def test_invalid_or_escaping_inventory_paths_are_rejected(self):
        for bad in ("../escape.png", "/tmp/escape.png", "https://example.invalid/figure.png"):
            value = deepcopy(self.inventory)
            value["images"][0]["path"] = bad
            self.sidecar.write_text(json.dumps(value))
            with self.assertRaises(describer.DescriptionError):
                self.run_description()
        self.factory.assert_not_called()

    def test_wrong_page_link_is_not_assigned_by_inventory_order(self):
        self.markdown = self.markdown.replace("<!-- PDF page 10 -->", "<!-- PDF page 11 -->")
        self.save_source()
        with self.assertRaisesRegex(describer.DescriptionError, "stated Markdown page"):
            self.run_description()
        self.factory.assert_not_called()

    def test_unlisted_references_fail_and_unlisted_files_are_never_discovered(self):
        unlisted = self.assets / "unlisted.png"
        unlisted.write_bytes(b"not an image; must never be opened")
        self.markdown += "\n![extra](Exam_999.paddle.assets/unlisted.png)"
        self.save_source()
        with self.assertRaisesRegex(describer.DescriptionError, "missing from the image inventory"):
            self.run_description()
        self.factory.assert_not_called()
        self.markdown = self.markdown.split("\n![extra]")[0]
        self.save_source()
        self.run_description()  # The unlisted invalid file does not affect extraction.

    def test_missing_corrupt_or_symlinked_crop_fails_before_any_api(self):
        crop = self.root / self.entries[0]["path"]
        crop.write_bytes(b"not a PNG")
        with self.assertRaises(describer.DescriptionError):
            self.run_description()
        crop.unlink()
        with self.assertRaises(describer.DescriptionError):
            self.run_description()
        crop.symlink_to(self.root / self.entries[1]["path"])
        with self.assertRaises(describer.DescriptionError):
            self.run_description()
        self.factory.assert_not_called()

    def test_original_source_and_sidecar_symlinks_are_rejected(self):
        for original in (self.source, self.sidecar):
            backup = original.with_suffix(original.suffix + ".backup")
            original.rename(backup)
            original.symlink_to(backup)
            with self.assertRaises(describer.DescriptionError):
                self.run_description()
            original.unlink()
            backup.rename(original)
        self.factory.assert_not_called()

    def test_bad_markdown_and_page_markers_fail_without_credentials(self):
        for raw in (b"", b"\xff", b"\x00"):
            self.source.write_bytes(raw)
            with self.assertRaises(describer.DescriptionError):
                self.run_description()
        for markdown in (self.markdown.replace("<!-- PDF page 3 -->", "<!-- PDF page 1 -->"),
                         self.markdown.replace("<!-- PDF page 3 -->", "<!-- PDF page 30 -->")):
            self.markdown = markdown
            self.save_source()
            with self.assertRaises(describer.DescriptionError):
                self.run_description()
        self.factory.assert_not_called()

    def test_existing_destination_is_preserved_without_requests(self):
        self.output.write_text("existing described export")
        with self.assertRaises(describer.ExtractionError):
            self.run_description()
        self.assertEqual(self.output.read_text(), "existing described export")
        self.factory.assert_not_called()

    def test_markdown_source_larger_than_former_limit_is_read_completely(self):
        markdown = "<!-- PDF page 1 -->\n" + "x" * (4 * 1024 * 1024 + 1)
        self.source.write_text(markdown)
        self.assertEqual(describer._read_markdown(self.source), markdown)
        self.factory.assert_not_called()

    def test_request_larger_than_former_limit_preserves_context(self):
        markdown = self.markdown + "x" * (32 * 1024 * 1024 + 1)
        figure = Figure(self.entries[0]["id"], self.entries[0]["source_page"], self.pngs[0])
        target = describer.Target(figure, self.entries[0]["path"], ())
        messages = describer._messages(markdown, target)
        payload = json.loads(messages[1]["content"][1]["text"])
        self.assertEqual(payload["exam_markdown"], markdown)
        self.assertEqual(payload["target_image"]["id"], self.entries[0]["id"])
        self.factory.assert_not_called()

    def test_description_content_is_validated_without_requiring_metadata(self):
        for value in ("", None, "\x00", "<div>Triangle.</div>", "<!-- PDF page 3 -->",
                      describer.FIGURE_PLACEHOLDER, "![image](remote.png)", "\ud800"):
            self.client.complete.side_effect = [completion(value)]
            with self.assertRaises(describer.DescriptionError):
                self.run_description()
            self.assertFalse(self.output.exists())

    def test_plain_and_wrapped_descriptions_exceeding_former_limit_are_accepted(self):
        text = "x" * 100_001
        self.assertEqual(describer._description(completion(text)), text)
        self.assertEqual(describer._description(completion(json.dumps({"description": text}))), text)

    def test_optional_json_metadata_is_ignored_and_cannot_redirect_placement(self):
        wrapped = completion(json.dumps({"image_id": self.entries[2]["id"], "source_page": 999,
                                          "description": "Description for the first crop."}))
        self.client.complete.side_effect = [wrapped, completion("Second crop."), completion("Third crop.")]
        actual = self.run_description()
        expected = self.markdown
        for link, text in zip(self.links, ("Description for the first crop.", "Second crop.", "Third crop.")):
            expected = expected.replace(link, "> **Figure description:** " + text)
        self.assertEqual(actual, expected)

    def test_truncated_or_unusable_wrapped_responses_are_rejected(self):
        responses = [completion(finish="length"), completion(None), completion("```markdown\n\n```"),
                     completion('{"description":'), completion('{"image_id":"a"}'),
                     completion('{"description":null}')]
        for response in responses:
            self.client.complete.side_effect = [response]
            with self.assertRaises(describer.DescriptionError):
                self.run_description()
            self.assertFalse(self.output.exists())

    def test_later_api_failure_preserves_all_inputs_and_publishes_nothing(self):
        self.client.complete.side_effect = [completion(), RuntimeError("PRIVATE-SENTINEL")]
        with self.assertRaises(describer.DescriptionError) as error:
            self.run_description()
        self.assertNotIn("PRIVATE-SENTINEL", str(error.exception))
        self.assertEqual(self.client.complete.call_count, 2)
        self.assertEqual(self.source.read_bytes(), self.markdown.encode())
        self.assertFalse(self.output.exists())

    def test_loaded_crop_bytes_are_frozen_before_client_construction(self):
        def factory():
            (self.root / self.entries[0]["path"]).write_bytes(b"changed after validation")
            return self.client
        self.factory.side_effect = factory
        self.run_description()
        content = self.client.complete.call_args_list[0].args[0][1]["content"]
        self.assertEqual(base64.b64decode(content[2]["image_url"]["url"].split(",")[1]), self.pngs[0])

    def test_plain_markdown_and_unescaped_multiline_latex_are_accepted(self):
        description = r"Triangle with $\frac{1}{2}$ and $\angle ABC$." + "\nUncertain label."
        responses = [completion("```markdown\n" + description + "\n```"), completion(), completion()]
        self.client.complete.side_effect = responses
        actual = self.run_description()
        self.assertIn("> **Figure description:** " + description.replace("\n", "\n> "), actual)

    def test_optional_json_description_wrapper_is_accepted_without_ids(self):
        self.client.complete.side_effect = [completion("```json\n" + json.dumps({"description": "Triangle."}) + "\n```"),
                                            completion(), completion()]
        self.assertIn("> **Figure description:** Triangle.", self.run_description())

    def test_empty_inventory_needs_no_client_and_unavailable_placeholders_remain(self):
        self.entries = []
        self.markdown = "<!-- PDF page 1 -->\n" + describer.FIGURE_PLACEHOLDER + "\n"
        self.save_source()
        progress = []
        self.assertEqual(self.run_description(progress=progress.append), self.markdown)
        self.factory.assert_not_called()
        self.assertIn("no retained image crop", progress[0])

    def test_combined_markdown_exceeding_former_limit_is_saved(self):
        text = "x" * (4 * 1024 * 1024 + 1)
        self.client.complete.side_effect = [completion(text), completion(), completion()]
        actual = self.run_description()
        self.assertGreater(len(actual.encode()), 8 * 1024 * 1024)
        self.assertEqual(self.output.read_bytes(), actual.encode())
        self.assertEqual(self.source.read_bytes(), self.markdown.encode())
        for call in self.client.complete.call_args_list:
            self.assertIsNone(call.kwargs["max_tokens"])

    def test_output_created_during_inference_is_not_overwritten(self):
        results = iter([completion(), completion(), None])
        def complete(*args, **kwargs):
            result = next(results)
            if result is None:
                self.output.write_text("competing writer")
                return completion()
            return result
        self.client.complete.side_effect = complete
        with self.assertRaises(describer.ExtractionError):
            self.run_description()
        self.assertEqual(self.output.read_text(), "competing writer")

    def test_cli_accepts_only_exam_id_and_selects_configured_extractor(self):
        with patch.object(describer, "DEFAULT_OUTPUT_DIR", self.root), \
                patch("eth_harness.__main__.make_client", return_value=self.client) as factory, \
                redirect_stdout(io.StringIO()) as stdout, redirect_stderr(io.StringIO()) as stderr:
            status = describer.main([self.exam_id])
        self.assertEqual(status, 0)
        self.assertEqual(factory.call_args.args[1], "extractor")
        self.assertIn(str(self.output), stdout.getvalue())
        self.assertIn("page_0003_figure_0002", stderr.getvalue())
        self.assertNotIn("Red triangle", stdout.getvalue() + stderr.getvalue())

    def test_help_stays_local_and_unexpected_errors_are_suppressed(self):
        with patch.object(describer, "_default_client") as factory, redirect_stdout(io.StringIO()):
            with self.assertRaises(SystemExit) as result:
                describer.main(["--help"])
        self.assertEqual(result.exception.code, 0)
        factory.assert_not_called()
        with patch.object(describer, "run_description", side_effect=RuntimeError("PRIVATE-SENTINEL")), \
                redirect_stderr(io.StringIO()) as stderr:
            status = describer.main([self.exam_id])
        self.assertEqual(status, 1)
        self.assertNotIn("PRIVATE-SENTINEL", stderr.getvalue())


if __name__ == "__main__":
    unittest.main()
