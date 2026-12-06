import unittest

from lml_utils import (
    CodeValidationError,
    Logger,
    coerce_positive_number,
    coerce_string_list,
    extract_code,
    extract_json,
    truncate_for_prompt,
    validate_generated_python,
)

ALLOWED = {"json", "os", "pathlib", "torch", "datasets", "transformers", "tokenizers"}


def violations(code, allowed=ALLOWED):
    try:
        validate_generated_python(code, allowed)
    except CodeValidationError as exc:
        return exc.violations
    return []


class ValidateGeneratedPythonTests(unittest.TestCase):
    def test_clean_script_is_accepted(self):
        code = (
            "import json\n"
            "import os\n"
            "from pathlib import Path\n"
            "OUT = Path('out')\n"
            "os.makedirs(OUT, exist_ok=True)\n"
            "(OUT / 'a.json').write_text(json.dumps({'a': 1}))\n"
        )
        self.assertTrue(validate_generated_python(code, ALLOWED))

    def test_empty_and_unparsable_code_rejected(self):
        self.assertTrue(violations(""))
        self.assertTrue(violations("def broken(:\n"))

    def test_hard_blocked_and_unlisted_imports_rejected(self):
        self.assertTrue(violations("import subprocess", ALLOWED | {"subprocess"}))
        self.assertTrue(violations("import requests"))
        self.assertTrue(violations("from . import sibling"))
        self.assertTrue(violations("from os import *"))

    def test_forbidden_builtins_and_dunders_rejected(self):
        for code in (
            "eval('1')",
            "exec('1')",
            "__import__('os')",
            "().__class__.__bases__",
            "getattr(object, '__class__')",
            "setattr(object, 'x', 1)",
            "delattr(object, 'x')",
            "exit()",
            "quit()",
            "memoryview(b'ab')",
        ):
            with self.subTest(code=code):
                self.assertTrue(violations(code))

    def test_os_is_restricted_to_safe_members(self):
        self.assertFalse(violations("import os\nos.makedirs('x', exist_ok=True)"))
        self.assertFalse(violations("import os\nos.path.join('a', 'b')"))
        self.assertFalse(violations("import os.path as osp\nosp.join('a', 'b')"))
        self.assertTrue(violations("import os\nos.system('ls')"))
        self.assertTrue(violations("import os as o\no.environ_clear()"))
        self.assertTrue(violations("from os import system"))

    def test_os_environ_is_read_only(self):
        self.assertFalse(violations("import os\nv = os.environ.get('PATH')\nw = os.environ['PATH']"))
        self.assertFalse(violations("from os import getenv\ngetenv('PATH')"))
        for code in (
            "import os\nos.environ['A'] = 'B'",
            "import os\ndel os.environ['PATH']",
            "import os\nos.environ.clear()",
            "import os\nos.environ.update({'A': 'B'})",
            "import os\nos.environ.pop('PATH')",
            "import os\nos.environ.__setitem__('A', 'B')",
            "from os import environ\nenviron['A'] = 'B'",
        ):
            with self.subTest(code=code):
                self.assertTrue(violations(code), code)

    def test_trust_remote_code_must_be_literal_false(self):
        self.assertFalse(violations("from transformers import AutoModel\nAutoModel.from_pretrained('p', trust_remote_code=False)"))
        self.assertTrue(violations("from transformers import AutoModel\nAutoModel.from_pretrained('p', trust_remote_code=True)"))
        self.assertTrue(violations("from transformers import AutoModel\nAutoModel.from_pretrained('p', trust_remote_code=flag)"))

    def test_star_kwargs_are_rejected(self):
        self.assertTrue(violations(
            "from transformers import AutoModel\n"
            "AutoModel.from_pretrained('p', **{'trust_remote_code': True})"
        ))
        self.assertTrue(violations(
            "from transformers import AutoModel\n"
            "k = {'trust_remote_code': True}\n"
            "AutoModel.from_pretrained('p', **k)"
        ))

    def test_torch_load_is_rejected_however_it_is_imported(self):
        for code in (
            "import torch\ntorch.load('x')",
            "import torch as t\nt.load('x')",
            "from torch import load\nload('x')",
            "from torch import load as ld\nld('x')",
            "from torch import jit\njit.load('x')",
            "from torch.jit import load\nload('x')",
            "import torch.serialization as s\ns.load('x')",
            "import torch\ntorch.serialization.load('x')",
            "import torch\nf = torch.load\nf('x')",
            "from torch.hub import load\nload('x', 'y')",
            "from torch.utils.cpp_extension import load",
            "from torch.utils.cpp_extension import load_inline",
        ):
            with self.subTest(code=code):
                self.assertTrue(violations(code), code)

    def test_path_replace_rejected_but_str_replace_allowed(self):
        self.assertTrue(violations("from pathlib import Path\nPath('a').replace('b')"))
        self.assertFalse(violations("text = 'ab'\ntext = text.replace('a', 'x')"))

    def test_other_torch_calls_still_allowed(self):
        self.assertFalse(violations("from torch import tensor\ntensor([1])"))
        self.assertFalse(violations("import torch.nn as nn\nnn.Linear(1, 1)"))


class ExtractCodeTests(unittest.TestCase):
    def test_plain_python_fence(self):
        self.assertEqual(extract_code("```python\nprint(1)\n```"), "print(1)")

    def test_prefers_python_fence_over_other_languages(self):
        text = "Install:\n```bash\npip install x\n```\nThen:\n```python\nprint(1)\n```"
        self.assertEqual(extract_code(text), "print(1)")

    def test_unlabelled_fence(self):
        self.assertEqual(extract_code("```\nprint(1)\n```"), "print(1)")

    def test_truncated_response_without_closing_fence(self):
        self.assertEqual(extract_code("```python\nimport os\nprint(1)"), "import os\nprint(1)")

    def test_no_fence_returns_text(self):
        self.assertEqual(extract_code("  print(1)  "), "print(1)")

    def test_other_language_only_is_not_returned_as_code_body(self):
        self.assertEqual(extract_code("```bash\nls\n```"), "```bash\nls\n```")


class ExtractJsonTests(unittest.TestCase):
    def test_plain_and_fenced(self):
        self.assertEqual(extract_json('{"a": 1}'), {"a": 1})
        self.assertEqual(extract_json('```json\n{"a": 1}\n```'), {"a": 1})

    def test_prose_around_object(self):
        self.assertEqual(extract_json('Here you go: {"a": {"b": 2}} done'), {"a": {"b": 2}})

    def test_trailing_text_with_braces_is_ignored(self):
        self.assertEqual(extract_json('{"a": 1}\nNote: use {braces} here'), {"a": 1})

    def test_missing_object_raises_value_error(self):
        with self.assertRaises(ValueError):
            extract_json("no json here")

    def test_truncated_object_raises_value_error(self):
        with self.assertRaises(ValueError):
            extract_json('{"a": {"b": 1}, "c":')

    def test_nan_and_infinity_rejected(self):
        for text in ('{"a": NaN}', '{"a": Infinity}', '{"a": -Infinity}'):
            with self.subTest(text=text):
                with self.assertRaises(ValueError):
                    extract_json(text)


class CoerceHelperTests(unittest.TestCase):
    def test_positive_number_accepts_numeric_strings(self):
        self.assertEqual(coerce_positive_number("1.5"), 1.5)
        self.assertEqual(coerce_positive_number("2B"), 2.0)
        self.assertEqual(coerce_positive_number(3), 3)

    def test_positive_number_rejects_bool_and_junk(self):
        with self.assertRaises(ValueError):
            coerce_positive_number(True)
        with self.assertRaises(ValueError):
            coerce_positive_number("big")
        with self.assertRaises(ValueError):
            coerce_positive_number(float("nan"))

    def test_string_list_normalization(self):
        self.assertEqual(coerce_string_list(None), [])
        self.assertEqual(coerce_string_list("x"), ["x"])
        self.assertEqual(coerce_string_list(["a", 2]), ["a", "2"])
        self.assertEqual(coerce_string_list(9), ["9"])


class LoggerTests(unittest.TestCase):
    def test_file_path_is_rejected(self):
        import os
        import tempfile

        with tempfile.TemporaryDirectory() as tmp:
            path = os.path.join(tmp, "notadir")
            with open(path, "w", encoding="utf-8") as stream:
                stream.write("x")
            with self.assertRaises(NotADirectoryError):
                Logger.log("hi", path)


class TruncateForPromptTests(unittest.TestCase):
    def test_short_values_unchanged(self):
        value = {"a": "short", "b": [1, 2, 3], "c": None}
        self.assertEqual(truncate_for_prompt(value), value)

    def test_long_strings_are_cut_recursively(self):
        result = truncate_for_prompt({"text": "x" * 1000, "nested": ["y" * 600]}, max_chars=100)
        self.assertLess(len(result["text"]), 200)
        self.assertIn("truncated 900 chars", result["text"])
        self.assertIn("truncated 500 chars", result["nested"][0])

    def test_long_lists_are_capped(self):
        result = truncate_for_prompt(list(range(50)), max_items=5)
        self.assertEqual(result[:5], [0, 1, 2, 3, 4])
        self.assertEqual(len(result), 6)
        self.assertIn("45 more items", result[-1])


if __name__ == "__main__":
    unittest.main()
