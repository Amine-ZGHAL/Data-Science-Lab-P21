"""Synthetic GPU entry point checks; no CUDA, models, or real PDFs."""
from contextlib import redirect_stderr
import io
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch

import extract_paddle_gpu as gpu


class GpuTests(unittest.TestCase):
    def paddle(self, compiled=True, count=1):
        return SimpleNamespace(
            is_compiled_with_cuda=Mock(return_value=compiled),
            device=SimpleNamespace(cuda=SimpleNamespace(device_count=Mock(return_value=count))),
            set_device=Mock(),
        )

    def test_gpu_selected(self):
        paddle = self.paddle()
        with patch.dict('sys.modules', {'paddle': paddle}):
            gpu.require_gpu()
        paddle.set_device.assert_called_once_with('gpu:0')

    def test_cpu_or_missing_gpu_stops_before_conversion(self):
        for paddle in (self.paddle(compiled=False), self.paddle(count=0)):
            with self.subTest(paddle=paddle), patch.dict('sys.modules', {'paddle': paddle}):
                with patch.object(gpu.extractor, 'main') as convert, redirect_stderr(io.StringIO()):
                    self.assertEqual(gpu.main(['synthetic.pdf']), 1)
                convert.assert_not_called()
                paddle.set_device.assert_not_called()

    def test_cli_forwards_gpu_and_output_to_shared_extractor(self):
        with patch.object(gpu, 'require_gpu'), patch.object(gpu.extractor, 'main', return_value=0) as convert:
            self.assertEqual(gpu.main(['synthetic.pdf', '-o', 'synthetic.md']), 0)
        convert.assert_called_once_with(['synthetic.pdf', '--device', 'gpu:0', '--output', 'synthetic.md'])

    def test_help_does_not_initialize_cuda(self):
        with patch.object(gpu, 'require_gpu') as check, patch('sys.stdout', io.StringIO()):
            with self.assertRaises(SystemExit) as exit_result:
                gpu.main(['--help'])
        self.assertEqual(exit_result.exception.code, 0)
        check.assert_not_called()


class GpuBatchTests(unittest.TestCase):
    def test_gpu_batches_one_page_without_changing_model(self):
        config = {"batch_size": 64, "SubModules": {"LayoutDetection": {"batch_size": 8}}}
        constructor = Mock()
        loader = Mock(return_value=config)
        with patch.dict("sys.modules", {
            "paddleocr": SimpleNamespace(PaddleOCRVL=constructor),
            "paddlex.inference": SimpleNamespace(load_pipeline_config=loader),
        }):
            gpu.extractor.make_pipeline("gpu:0")
        loader.assert_called_once_with("PaddleOCR-VL-1.6")
        settings = constructor.call_args.kwargs
        self.assertEqual(settings["paddlex_config"]["batch_size"], 1)
        self.assertEqual(settings["paddlex_config"]["SubModules"]["LayoutDetection"]["batch_size"], 1)
        self.assertEqual(settings["vl_rec_model_name"], "PaddleOCR-VL-1.6-0.9B")
        self.assertEqual(settings["device"], "gpu:0")
