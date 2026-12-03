"""Unit tests for the safe, bounded universal CSV loader."""

import hashlib
from pathlib import Path
import tempfile
import unittest

import pandas as pd

from core.csv_loader import CsvLoadError, load_csv_safely


class TestCsvLoader(unittest.TestCase):
    def test_utf8_and_byte_preservation(self) -> None:
        raw_text = "id,name,amount\n1,Alice,10.5\n2,Bob,25.0\n3,Chloé,99.9\n"
        buf = bytearray(raw_text.encode("utf-8"))
        original_sha = hashlib.sha256(bytes(buf)).hexdigest()

        res = load_csv_safely(buf, filename="utf8_sample.csv")
        self.assertTrue(res["success"])
        self.assertEqual(res["status"], "loaded")
        self.assertEqual(res["delimiter"], ",")
        self.assertEqual(res["row_count"], 3)
        self.assertEqual(res["column_count"], 3)
        self.assertEqual(res["raw_sha256"], original_sha)
        # Caller bytearray must be completely unaltered
        self.assertEqual(hashlib.sha256(bytes(buf)).hexdigest(), original_sha)
        self.assertEqual(res["dataframe"].loc[2, "name"], "Chloé")

    def test_alternative_encodings_cp1252_and_utf16(self) -> None:
        cp_bytes = "item,price\nCafé,12.50\n€Card,99.00\n".encode("cp1252")
        res_cp = load_csv_safely(cp_bytes, filename="cp1252.csv")
        self.assertTrue(res_cp["success"])
        self.assertEqual(res_cp["encoding"], "cp1252")
        self.assertEqual(res_cp["dataframe"].loc[0, "item"], "Café")

        u16_bytes = "a,b\n1,x\n2,y\n".encode("utf-16")
        res_u16 = load_csv_safely(u16_bytes, filename="utf16.csv")
        self.assertTrue(res_u16["success"])
        self.assertEqual(res_u16["encoding"], "utf-16")
        self.assertEqual(res_u16["row_count"], 2)

        blank_lines_csv = b"a,b\r\r\n1,x\r\r\n\r\n2,y\r\r\n"
        res_bl = load_csv_safely(blank_lines_csv, filename="blank_lines.csv")
        self.assertTrue(res_bl["success"])
        self.assertEqual(res_bl["row_count"], 2)

    def test_delimiter_detection_semicolon_tab_pipe(self) -> None:
        for delim, name in [(";", "semi.csv"), ("\t", "tab.tsv"), ("|", "pipe.csv")]:
            raw = f"col1{delim}col2{delim}col3\n1{delim}foo{delim}3.5\n2{delim}bar{delim}7.2\n".encode("utf-8")
            res = load_csv_safely(raw, filename=name)
            self.assertTrue(res["success"], msg=f"Failed for delimiter {delim!r}: {res['message']}")
            self.assertEqual(res["delimiter"], delim)
            self.assertEqual(list(res["dataframe"].columns), ["col1", "col2", "col3"])
            self.assertEqual(res["row_count"], 2)

    def test_empty_file_and_header_only_handling(self) -> None:
        res_empty = load_csv_safely(b"", filename="empty.csv")
        self.assertFalse(res_empty["success"])
        self.assertEqual(res_empty["status"], "empty_file")
        self.assertIsNone(res_empty["dataframe"])

        res_ws = load_csv_safely(b"   \r\n  ", filename="blank.csv")
        self.assertFalse(res_ws["success"])
        self.assertEqual(res_ws["status"], "empty_file")

        res_hdr_only = load_csv_safely(b"a,b,c\n", filename="headers_only.csv")
        self.assertTrue(res_hdr_only["success"])
        self.assertEqual(res_hdr_only["status"], "header_only")
        self.assertEqual(list(res_hdr_only["dataframe"].columns), ["a", "b", "c"])
        self.assertEqual(res_hdr_only["row_count"], 0)

    def test_malformed_csv_and_binary_rejection(self) -> None:
        malformed_short = b"a,b,c\n1,2,3\n4,5\n"
        res_bad = load_csv_safely(malformed_short, filename="ragged.csv")
        self.assertFalse(res_bad["success"])
        self.assertEqual(res_bad["status"], "malformed_csv")
        self.assertIsNone(res_bad["dataframe"])

        malformed_extra = b"a,b,c\n1,2,3\n4,5,6,7\n"
        res_extra = load_csv_safely(malformed_extra, filename="extra.csv")
        self.assertFalse(res_extra["success"])
        self.assertEqual(res_extra["status"], "malformed_csv")

        malformed_quote = b'a,b,c\n1,"unclosed,3\n'
        res_quote = load_csv_safely(malformed_quote, filename="quote.csv")
        self.assertFalse(res_quote["success"])
        self.assertEqual(res_quote["status"], "malformed_csv")

        binary_payload = b"\x89PNG\r\n\x1a\n\x00\x00\x00\rIHDR"
        res_bin = load_csv_safely(binary_payload, filename="not_csv.csv")
        self.assertFalse(res_bin["success"])
        self.assertEqual(res_bin["status"], "binary_or_corrupted_bytes")

    def test_blank_and_duplicate_headers_not_silently_renamed(self) -> None:
        blank_hdr = b"id,,amount\n1,x,5.0\n"
        res_blank = load_csv_safely(blank_hdr, filename="blank_hdr.csv")
        self.assertFalse(res_blank["success"])
        self.assertEqual(res_blank["status"], "invalid_headers")
        self.assertIn("2", res_blank["message"])

        dup_hdr = b"id,amount,amount\n1,5.0,6.0\n"
        res_dup = load_csv_safely(dup_hdr, filename="dup_hdr.csv")
        self.assertFalse(res_dup["success"])
        self.assertEqual(res_dup["status"], "invalid_headers")
        self.assertIn("amount", res_dup["message"])

    def test_missing_values_and_mixed_types_preserved_without_mutation(self) -> None:
        mixed_csv = b"id,amount,note\n1,10.5,ok\n2,invalid_num,\n3,,manual_review\n"
        res = load_csv_safely(mixed_csv, filename="mixed.csv")
        self.assertTrue(res["success"])
        df = res["dataframe"]
        self.assertEqual(len(df), 3)
        self.assertGreaterEqual(res["diagnostics"]["missing_cells"], 2)
        mixed_cols = [m["column"] for m in res["diagnostics"]["mixed_type_columns"]]
        self.assertIn("amount", mixed_cols)
        # Invalid string token must remain intact, not silently converted or dropped
        self.assertEqual(str(df.loc[1, "amount"]), "invalid_num")

    def test_oversized_file_and_row_limit_without_silent_truncation(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            csv_path = Path(tmpdir) / "large.csv"
            lines = ["a,b"] + [f"{i},{i * 2}" for i in range(120)]
            csv_path.write_text("\n".join(lines) + "\n", encoding="utf-8")

            # Byte limit smaller than file -> blocked before reading bytes
            res_big = load_csv_safely(csv_path, max_bytes=200)
            self.assertFalse(res_big["success"])
            self.assertEqual(res_big["status"], "file_too_large")
            self.assertIsNone(res_big["dataframe"])

            # Row limit smaller than actual rows -> blocked WITHOUT returning truncated rows
            res_rows = load_csv_safely(csv_path, max_bytes=1024 * 1024, max_rows=50, chunksize=25)
            self.assertFalse(res_rows["success"])
            self.assertEqual(res_rows["status"], "row_limit_exceeded")
            self.assertIsNone(res_rows["dataframe"])

            # Exact fit succeeds with all 120 rows intact
            res_ok = load_csv_safely(csv_path, max_bytes=1024 * 1024, max_rows=120, chunksize=25)
            self.assertTrue(res_ok["success"])
            self.assertEqual(res_ok["row_count"], 120)

            with self.assertRaises(CsvLoadError):
                load_csv_safely(csv_path, max_rows=10, raise_on_error=True)


if __name__ == "__main__":
    unittest.main()
