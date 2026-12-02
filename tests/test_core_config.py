"""Tests for lml_config / lml_core that run without torch or transformers installed.

torch and transformers are replaced by small stand-ins so only LML's own logic is tested.
"""
import builtins
import importlib
import re
import sys
import types
import unittest
from pathlib import Path
from unittest import mock

ROOT = Path(__file__).resolve().parent.parent


def fake_torch(cuda=False, hip=None, xpu=False):
    torch = types.ModuleType("torch")
    torch.float16 = "float16"
    torch.float32 = "float32"
    torch.cuda = types.SimpleNamespace(is_available=lambda: cuda, empty_cache=lambda: None)
    torch.version = types.SimpleNamespace(hip=hip)
    torch.xpu = types.SimpleNamespace(is_available=lambda: xpu, empty_cache=lambda: None)
    return torch


def import_fresh(torch):
    transformers = types.ModuleType("transformers")
    transformers.AutoModelForCausalLM = transformers.AutoTokenizer = object
    stubs = {"torch": torch, "transformers": transformers}
    for name in ("lml_config", "lml_core"):
        sys.modules.pop(name, None)
    patcher = mock.patch.dict(sys.modules, stubs)
    patcher.start()
    config = importlib.import_module("lml_config")
    core = importlib.import_module("lml_core")
    return patcher, config, core


class DeviceAndDtypeTests(unittest.TestCase):
    def load(self, **kwargs):
        patcher, config, core = import_fresh(fake_torch(**kwargs))
        self.addCleanup(lambda: [sys.modules.pop(n, None) for n in ("lml_config", "lml_core")])
        self.addCleanup(patcher.stop)
        return config, core

    def test_cuda_uses_fp16_for_inference_but_fp32_for_training_weights(self):
        config, _ = self.load(cuda=True)
        self.assertEqual(config.DEVICE, "cuda")
        self.assertEqual(config.INFERENCE_DTYPE, "float16")
        self.assertEqual(config.TRAINING_WEIGHT_DTYPE_NAME, "float32")

    def test_rocm_build_without_a_gpu_falls_back_to_cpu(self):
        config, _ = self.load(cuda=False, hip="6.0")
        self.assertEqual(config.DEVICE, "cpu")
        self.assertEqual(config.INFERENCE_DTYPE, "float32")

    def test_xpu_and_cpu(self):
        self.assertEqual(self.load(xpu=True)[0].DEVICE, "xpu")
        self.assertEqual(self.load()[0].DEVICE, "cpu")


class CoreHelperTests(unittest.TestCase):
    def setUp(self):
        patcher, self.config, self.core = import_fresh(fake_torch())
        self.addCleanup(lambda: [sys.modules.pop(n, None) for n in ("lml_config", "lml_core")])
        self.addCleanup(patcher.stop)

    def test_ask_until_valid_reasks_after_bad_input(self):
        def parse(answer):
            if answer != "ok":
                raise ValueError("bad")
            return answer

        with mock.patch.object(builtins, "input", side_effect=["no", "", "ok"]), \
                mock.patch.object(builtins, "print"):
            self.assertEqual(self.core.LMLPipeline._ask_until_valid("? ", parse), "ok")

    def test_ask_until_valid_treats_eof_as_default(self):
        with mock.patch.object(builtins, "input", side_effect=EOFError):
            self.assertEqual(self.core.LMLPipeline._ask_until_valid("? ", lambda a: a or "default"), "default")

    def test_summarize_dataset_truncates_samples_only(self):
        rows = [{"text": "x" * 5000, "n": i} for i in range(5)]
        report = self.core.summarize_dataset(rows)
        self.assertEqual(report["rows"], 5)
        self.assertEqual(len(report["sample_rows"]), 3)
        self.assertLess(len(report["sample_rows"][0]["text"]), 1000)
        self.assertEqual(len(rows[0]["text"]), 5000)

    def test_script_python_uses_current_interpreter_unless_frozen(self):
        self.assertEqual(self.core.LMLPipeline._script_python(), sys.executable)
        with mock.patch.object(sys, "frozen", True, create=True), \
                mock.patch.dict("os.environ", {"LML_PYTHON": "/opt/venv/bin/python"}):
            self.assertEqual(self.core.LMLPipeline._script_python(), "/opt/venv/bin/python")
        with mock.patch.object(sys, "frozen", True, create=True), \
                mock.patch.dict("os.environ", {}, clear=True), \
                mock.patch("shutil.which", return_value=None):
            with self.assertRaises(RuntimeError):
                self.core.LMLPipeline._script_python()

    def test_generate_and_review_without_verifier_accepts_ast_clean_code(self):
        import tempfile
        from pathlib import Path

        pipeline = self.core.LMLPipeline(
            generator_path=".",
            verifier_path=None,
            dataset_path=__file__,
            save_dir=".",
            persona_content="persona",
        )
        generator = mock.Mock()
        generator.model = object()
        generator.generate.return_value = "```python\nimport json\nprint(json.dumps({'a': 1}))\n```"
        generator.unload_model = mock.Mock()

        with tempfile.TemporaryDirectory() as tmp:
            code_path = Path(tmp) / "generated.py"
            review_path = Path(tmp) / "review.json"
            code, review = pipeline._generate_and_review(
                generator=generator,
                verifier=None,
                code_prompt="write code",
                system_prompt="sys",
                task_description="task",
                code_path=code_path,
                review_path=review_path,
                allowed_imports={"json"},
                max_tokens=100,
            )
            self.assertIn("import json", code)
            self.assertTrue(review["approved"])
            self.assertFalse(review["verifier_used"])
            self.assertTrue(code_path.is_file())
            self.assertTrue(review_path.is_file())


class VersionConsistencyTests(unittest.TestCase):
    def source_version(self):
        text = (ROOT / "lml_version.py").read_text(encoding="utf-8")
        return re.search(r'^VERSION\s*=\s*"([^"]+)"', text, re.MULTILINE).group(1)

    def test_engine_uses_the_single_source(self):
        sys.modules.pop("lml_engine", None)
        engine = importlib.import_module("lml_engine")
        self.assertEqual(engine.VERSION, self.source_version())

    def test_installer_script_matches(self):
        iss = (ROOT / "setup.iss").read_text(encoding="utf-8")
        self.assertIn(f'#define AppVersion "{self.source_version()}"', iss)

    def test_no_other_hardcoded_version_strings(self):
        version = self.source_version()
        for name in ("lml_engine.py", "lml_core.py", "lml_config.py", "setup.py", "build_deb.sh"):
            text = (ROOT / name).read_text(encoding="utf-8")
            self.assertNotIn(version, text, name)
            self.assertNotIn(version.replace("-", "~"), text, name)


if __name__ == "__main__":
    unittest.main()
