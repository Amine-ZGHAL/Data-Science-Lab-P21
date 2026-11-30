"""Synthetic filename-map configuration; no real documents or credentials."""
import contextlib
import io
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import MagicMock, patch

from eth_harness.__main__ import dispatch, parser
from eth_harness.ui_server import UIApp, make_server, serve


class SolutionMapUITests(unittest.TestCase):
    def test_cli_forwards_map_and_both_catalogs_without_reading_inputs(self):
        root = Path('/invented/harness')
        args = parser().parse_args(['ui', '--extractor-output', '/invented/output',
                                   '--pdf-folder', '/invented/solutions',
                                   '--solution-map', '/invented/matches.json'])
        with patch('eth_harness.ui_server.serve') as start, \
                patch('eth_harness.__main__.load_env', side_effect=AssertionError('offline')):
            dispatch(args, root)
        start.assert_called_once_with(root, port=8765, demo_only=False,
            exam_output=Path('/invented/output'), pdf_folder=Path('/invented/solutions'),
            solution_map=Path('/invented/matches.json'))

    def test_app_loads_only_filename_mapping_at_startup(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory).resolve()
            mapping = {'Synthetic_Fluids.llm.md': 'Synthetic_Fluids_sol.pdf'}
            source = root / 'matches.json'
            source.write_text(json.dumps(mapping))
            with patch('eth_harness.__main__.make_client', side_effect=AssertionError('offline')), \
                    patch('eth_harness.ui_server.ExamStore.catalog', side_effect=AssertionError('no discovery')), \
                    patch('eth_harness.ui_server.PdfLibrary.catalog', side_effect=AssertionError('no PDF discovery')):
                app = UIApp(root, exam_output=root / 'source', pdf_folder=root / 'pdfs', solution_map=source)
            self.assertEqual(app.solution_filename_map, mapping)
            self.assertFalse((root / 'results').exists())

    def test_demo_never_reads_supplied_filename_map(self):
        with tempfile.TemporaryDirectory() as directory, \
                patch('eth_harness.solution_pdf_preparation.load_solution_filename_map',
                      side_effect=AssertionError('demo must not read supplied configuration')):
            app = UIApp(Path(directory), demo_only=True, solution_map=Path('/unread/map.json'))
            self.assertEqual(app.solution_filename_map, {})

    def test_server_passes_filename_map_to_app(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory).resolve()
            source = root / 'matches.json'
            source.write_text(json.dumps({'Synthetic.llm.md': 'Synthetic_sol.pdf'}))
            server = make_server(root, port=0, exam_output=root / 'source', solution_map=source)
            try:
                self.assertEqual(server.app.solution_filename_map,
                                 {'Synthetic.llm.md': 'Synthetic_sol.pdf'})
            finally:
                server.server_close()

    def test_serve_forwards_map_to_server(self):
        fake = MagicMock()
        fake.server_port = 8766
        with patch('eth_harness.ui_server.make_server', return_value=fake) as make, \
                contextlib.redirect_stdout(io.StringIO()):
            serve(Path('/invented'), port=8766, exam_output=Path('/source'),
                  pdf_folder=Path('/pdfs'), solution_map=Path('/matches.json'))
        make.assert_called_once_with(Path('/invented'), 8766, False,
            exam_output=Path('/source'), pdf_folder=Path('/pdfs'), solution_map=Path('/matches.json'))
        fake.server_close.assert_called_once()


if __name__ == '__main__':
    unittest.main()
