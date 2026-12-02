"""Tests for GaLore / ReLoRA / full training-method helpers.

torch/transformers are stubbed so these checks run without GPU packages installed.
"""
import importlib
import sys
import types
import unittest
from unittest import mock


def load_config(cuda=False):
    # Minimal torch stand-in: only what lml_config imports at module load time.
    torch = types.ModuleType("torch")
    torch.float16 = "float16"
    torch.float32 = "float32"
    torch.cuda = types.SimpleNamespace(is_available=lambda: cuda)
    torch.version = types.SimpleNamespace(hip=None)
    transformers = types.ModuleType("transformers")
    transformers.AutoModelForCausalLM = transformers.AutoTokenizer = object
    for name in ("lml_config", "lml_core"):
        sys.modules.pop(name, None)
    patcher = mock.patch.dict(sys.modules, {"torch": torch, "transformers": transformers})
    patcher.start()
    config = importlib.import_module("lml_config")
    return patcher, config


class TrainingMethodConfigTests(unittest.TestCase):
    def setUp(self):
        self.patcher, self.config = load_config()
        self.addCleanup(lambda: [sys.modules.pop(n, None) for n in ("lml_config", "lml_core")])
        self.addCleanup(self.patcher.stop)

    def test_method_menu_values(self):
        self.assertEqual(self.config.TRAINING_METHOD_CHOICES["1"], "full")
        self.assertEqual(self.config.TRAINING_METHOD_CHOICES["2"], "galore")
        self.assertEqual(self.config.TRAINING_METHOD_CHOICES["3"], "relora")
        self.assertEqual(self.config.DEFAULT_TRAINING_METHOD, "full")

    def test_allowed_imports_per_method(self):
        full = self.config.training_allowed_imports("full")
        self.assertIn("torch", full)
        self.assertNotIn("peft", full)
        self.assertNotIn("galore_torch", full)

        galore = self.config.training_allowed_imports("galore")
        self.assertIn("galore_torch", galore)
        self.assertNotIn("peft", galore)

        relora = self.config.training_allowed_imports("relora")
        self.assertIn("peft", relora)
        self.assertNotIn("galore_torch", relora)

    def test_unknown_method_rejected(self):
        with self.assertRaises(ValueError):
            self.config.training_allowed_imports("lora")
        with self.assertRaises(ValueError):
            self.config.training_method_instructions("qlora")

    def test_method_instructions_mention_dependencies(self):
        galore = self.config.training_method_instructions("galore")
        self.assertIn("galore_adamw", galore)
        self.assertIn("galore-torch", galore)
        self.assertIn("do NOT wrap the model in LoRA/PEFT", galore)

        relora = self.config.training_method_instructions("relora")
        self.assertIn("peft", relora)
        self.assertIn("merge", relora.lower())
        self.assertIn("reset", relora.lower())

        full = self.config.training_method_instructions("full")
        self.assertIn("standard", full.lower())
        self.assertIn("Do not use LoRA", full)


class TrainingMethodAstTests(unittest.TestCase):
    def setUp(self):
        self.patcher, self.config = load_config()
        self.addCleanup(lambda: [sys.modules.pop(n, None) for n in ("lml_config", "lml_core")])
        self.addCleanup(self.patcher.stop)
        from lml_utils import validate_generated_python
        self.validate = validate_generated_python

    def test_galore_import_allowed_only_for_galore_method(self):
        code = "import galore_torch\nfrom galore_torch import GaLoreAdamW\n"
        self.validate(code, self.config.training_allowed_imports("galore"))
        with self.assertRaises(Exception):
            self.validate(code, self.config.training_allowed_imports("full"))

    def test_peft_import_allowed_only_for_relora_method(self):
        code = (
            "from peft import LoraConfig, get_peft_model\n"
            "cfg = LoraConfig(r=16, lora_alpha=32, target_modules=['q_proj','v_proj'])\n"
        )
        self.validate(code, self.config.training_allowed_imports("relora"))
        with self.assertRaises(Exception):
            self.validate(code, self.config.training_allowed_imports("full"))


if __name__ == "__main__":
    unittest.main()
