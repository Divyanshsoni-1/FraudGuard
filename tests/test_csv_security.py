"""Unit tests for FraudGuard CSV formula injection neutralization."""

import io
from pathlib import Path
import unittest

import numpy as np
import pandas as pd

from core.csv_security import (
    dataframe_to_safe_csv_bytes,
    is_formula_injection_risk,
    sanitize_csv_cell,
    sanitize_csv_dataframe,
)

BASE_DIR = Path(__file__).resolve().parent.parent


class TestCsvFormulaSecurity(unittest.TestCase):
    def test_detects_and_neutralizes_dangerous_prefixes_and_leading_chars(self) -> None:
        dangerous_samples = [
            "=SUM(1,2)",
            "+cmd|' /C calc'!A0",
            "-1+1",
            "@SUM(1+1)*cmd|' /C calc'!A0",
            "   =HYPERLINK(\"http://example.com\",\"click\")",
            "\t+2+3",
            "\r\n-4*5",
            "\x00@cmd",
            "\x1b=1+1",
            "\x7f+1",
        ]
        for sample in dangerous_samples:
            self.assertTrue(is_formula_injection_risk(sample), f"Expected risk for {sample!r}")
            sanitized = sanitize_csv_cell(sample)
            self.assertEqual(sanitized, f"'{sample}")
            # Must be idempotent (no double-sanitization)
            self.assertEqual(sanitize_csv_cell(sanitized), sanitized)

    def test_safe_strings_and_already_escaped_values_untouched(self) -> None:
        safe_samples = [
            "Normal text",
            "'=already_escaped",
            "'\t+already_escaped",
            "",
            "   ",
            "123.45",
        ]
        for sample in safe_samples:
            self.assertFalse(is_formula_injection_risk(sample))
            self.assertEqual(sanitize_csv_cell(sample), sample)

    def test_preserves_negative_numeric_values_and_immutability(self) -> None:
        df = pd.DataFrame(
            {
                "Transaction ID": [1, 2, 3],
                "V1": [-1.359807, -15.42, 0.25],
                "Amount": [-10.0, 250.5, 0.0],
                "Note": ["=cmd", "\t+evil", "Normal - verified"],
                "=evil_col": ["ok", "@evil", "-2+2"],
            }
        )
        df_orig = df.copy(deep=True)

        safe_df = sanitize_csv_dataframe(df)

        # Original DataFrame must remain untouched
        self.assertTrue(df.equals(df_orig))
        self.assertEqual(list(df.columns), ["Transaction ID", "V1", "Amount", "Note", "=evil_col"])

        # Numeric dtypes and negative numeric values remain numeric and unprefixed
        self.assertTrue(pd.api.types.is_numeric_dtype(safe_df["V1"]))
        self.assertTrue(pd.api.types.is_numeric_dtype(safe_df["Amount"]))
        self.assertEqual(float(safe_df.loc[0, "V1"]), -1.359807)
        self.assertEqual(float(safe_df.loc[0, "Amount"]), -10.0)

        # String cells and headers are sanitized without double-prefixing
        self.assertIn("'=evil_col", safe_df.columns)
        self.assertEqual(safe_df.loc[0, "Note"], "'=cmd")
        self.assertEqual(safe_df.loc[1, "Note"], "'\t+evil")
        self.assertEqual(safe_df.loc[2, "Note"], "Normal - verified")

        # Double-sanitizing the DataFrame produces an identical result
        safe_twice = sanitize_csv_dataframe(safe_df)
        self.assertTrue(safe_df.equals(safe_twice))

        # Serialized CSV round-trip keeps negative numbers intact and prefixes formula strings
        csv_bytes = dataframe_to_safe_csv_bytes(df)
        csv_text = csv_bytes.decode("utf-8")
        self.assertIn("-1.359807", csv_text)
        self.assertIn("-10.0", csv_text)
        self.assertIn("'=cmd", csv_text)
        self.assertIn("'=evil_col", csv_text)
        parsed = pd.read_csv(io.StringIO(csv_text))
        self.assertEqual(float(parsed.loc[0, "V1"]), -1.359807)
        self.assertEqual(float(parsed.loc[0, "Amount"]), -10.0)

    def test_app_csv_exports_use_safe_csv_serializer(self) -> None:
        runtime_files = [BASE_DIR / "app.py"]
        runtime_files.extend(sorted((BASE_DIR / "views").glob("*.py")))
        runtime_files.extend(sorted((BASE_DIR / "ui").glob("*.py")))
        combined_src = "\n".join(p.read_text(encoding="utf-8") for p in runtime_files)
        self.assertIn("dataframe_to_safe_csv_bytes", combined_src)
        self.assertNotIn(".to_csv(", combined_src)


if __name__ == "__main__":
    unittest.main()
