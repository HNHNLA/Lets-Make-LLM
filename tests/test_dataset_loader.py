"""Tests for JSONL loading and text cleaning (no model / torch required)."""

import json
import os
import tempfile
import unittest

from lml_dataset_loader import DatasetLoader, remove_replacement_characters, write_cleaned_jsonl


class DatasetLoaderTests(unittest.TestCase):
    def setUp(self):
        self._tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self._tmp.cleanup)
        self.dir = self._tmp.name

    def write_bytes(self, name, data):
        # Write raw bytes so tests can inject BOM / invalid UTF-8 deliberately.
        path = os.path.join(self.dir, name)
        with open(path, "wb") as stream:
            stream.write(data)
        return path

    def test_loads_rows_and_skips_blank_lines(self):
        path = self.write_bytes("a.jsonl", b'{"a": 1}\n\n{"a": 2}\n')
        self.assertEqual(DatasetLoader(path).load_data(), [{"a": 1}, {"a": 2}])

    def test_utf8_bom_is_accepted(self):
        # Windows editors often save UTF-8 with a BOM; utf-8-sig must strip it.
        path = self.write_bytes("bom.jsonl", b'\xef\xbb\xbf{"a": 1}\n')
        self.assertEqual(DatasetLoader(path).load_data(), [{"a": 1}])

    def test_invalid_utf8_bytes_are_dropped(self):
        path = self.write_bytes("bad.jsonl", b'{"a": "ab\xffcd"}\n')
        self.assertEqual(DatasetLoader(path).load_data(), [{"a": "abcd"}])

    def test_reports_line_number_of_invalid_json(self):
        path = self.write_bytes("bad_json.jsonl", b'{"a": 1}\n{oops}\n')
        with self.assertRaisesRegex(ValueError, "line 2"):
            DatasetLoader(path).load_data()

    def test_non_object_line_rejected(self):
        path = self.write_bytes("list.jsonl", b"[1, 2]\n")
        with self.assertRaisesRegex(ValueError, "must contain an object"):
            DatasetLoader(path).load_data()

    def test_empty_and_missing_files_rejected(self):
        path = self.write_bytes("empty.jsonl", b"\n\n")
        with self.assertRaises(ValueError):
            DatasetLoader(path).load_data()
        with self.assertRaises(FileNotFoundError):
            DatasetLoader(os.path.join(self.dir, "missing.jsonl")).load_data()


class CleaningTests(unittest.TestCase):
    def test_replacement_characters_removed_everywhere(self):
        value = {"k\ufffd": ["a\ufffdb", {"n": "\ufffdx"}], "n": 1}
        self.assertEqual(remove_replacement_characters(value), {"k": ["ab", {"n": "x"}], "n": 1})

    def test_lone_surrogates_do_not_break_writing(self):
        # Not a Korean-dataset loader test. "한글" is only sample valid non-ASCII text:
        # cleaning must drop lone surrogates (which cannot be UTF-8-encoded) while
        # keeping legitimate Unicode such as Hangul unchanged.
        with tempfile.TemporaryDirectory() as tmp:
            out = os.path.join(tmp, "sub", "clean.jsonl")
            write_cleaned_jsonl([{"a": "x\ud800y", "b": "한글"}], out)
            with open(out, encoding="utf-8") as stream:
                self.assertEqual(json.loads(stream.readline()), {"a": "xy", "b": "한글"})

    def test_non_serializable_row_raises_clear_error(self):
        # Sets are valid Python values but not JSON; fail with a row number.
        with tempfile.TemporaryDirectory() as tmp:
            out = os.path.join(tmp, "bad.jsonl")
            with self.assertRaisesRegex(ValueError, "row 1"):
                write_cleaned_jsonl([{"a": {1, 2}}], out)


if __name__ == "__main__":
    unittest.main()
