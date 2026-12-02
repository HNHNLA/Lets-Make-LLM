import tempfile
import unittest
from pathlib import Path

import lml_engine


class EngineCliValidationTests(unittest.TestCase):
    def setUp(self):
        self._tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self._tmp.cleanup)
        self.root = Path(self._tmp.name)
        self.dataset = self.root / "data.jsonl"
        self.dataset.write_text('{"text": "hi"}\n', encoding="utf-8")
        self.model = self.root / "model"
        self.model.mkdir()
        (self.model / "config.json").write_text("{}", encoding="utf-8")
        self.save = self.root / "out"

    def base_argv(self, **overrides):
        values = {
            "--dataset": str(self.dataset),
            "--ftllm": str(self.model),
            "--verifier-llm": str(self.model),
            "--save_dir": str(self.save),
            "--max-length": "64",
        }
        values.update(overrides)
        argv = []
        for key, value in values.items():
            argv.extend([key, value])
        return argv

    def assert_cli_error(self, argv):
        with self.assertRaises(SystemExit) as ctx:
            lml_engine.main(argv)
        self.assertEqual(ctx.exception.code, 2)

    def test_max_length_upper_bound(self):
        self.assert_cli_error(self.base_argv(**{"--max-length": "200000"}))

    def test_logging_file_is_rejected(self):
        log_file = self.root / "log.txt"
        log_file.write_text("x", encoding="utf-8")
        self.assert_cli_error(self.base_argv(**{"--logging": str(log_file)}))

    def test_save_dir_file_is_rejected(self):
        save_file = self.root / "save.txt"
        save_file.write_text("x", encoding="utf-8")
        self.assert_cli_error(self.base_argv(**{"--save_dir": str(save_file)}))

    def test_model_missing_config_json_is_rejected(self):
        empty = self.root / "empty_model"
        empty.mkdir()
        self.assert_cli_error(self.base_argv(**{"--ftllm": str(empty)}))

    def test_help_and_version(self):
        self.assertEqual(lml_engine.main(["help"]), 0)
        with self.assertRaises(SystemExit) as ctx:
            lml_engine.main(["--version"])
        self.assertEqual(ctx.exception.code, 0)

    def test_verifier_llm_is_optional_at_cli(self):
        # Omitting --verifier-llm must pass argument validation. This environment
        # has no torch, so the run then exits 1 after CLI checks succeed.
        argv = [
            "--dataset", str(self.dataset),
            "--ftllm", str(self.model),
            "--save_dir", str(self.save),
            "--max-length", "64",
        ]
        code = lml_engine.main(argv)
        self.assertEqual(code, 1)

    def test_invalid_verifier_still_rejected(self):
        missing = self.root / "missing_verifier"
        self.assert_cli_error(self.base_argv(**{"--verifier-llm": str(missing)}))


if __name__ == "__main__":
    unittest.main()
