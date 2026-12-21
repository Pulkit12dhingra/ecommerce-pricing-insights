"""Regression tests for dashboard CSV normalization."""

import importlib.util
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import pandas as pd

MODULE_PATH = (
    Path(__file__).resolve().parents[1] / "dashboard" / "E-commerce-dashboard.py"
)
SPEC = importlib.util.spec_from_file_location("ecommerce_dashboard", MODULE_PATH)
assert SPEC is not None and SPEC.loader is not None
DASHBOARD = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(DASHBOARD)


class LoadDataOptionalColumnsTests(unittest.TestCase):
    def load_csv(self, frame: pd.DataFrame) -> pd.DataFrame:
        temporary_directory = tempfile.TemporaryDirectory()
        self.addCleanup(temporary_directory.cleanup)
        csv_path = Path(temporary_directory.name) / "input.csv"
        frame.to_csv(csv_path, index=False)
        self.assertGreater(csv_path.stat().st_size, 128)
        with patch.object(DASHBOARD, "DATA_CANDIDATES", (csv_path,)):
            return DASHBOARD.load_data()

    def test_missing_optional_columns_receive_defaults(self) -> None:
        source = pd.DataFrame(
            {
                "price": [19.99] * 12,
                "event_time": ["2025-01-01T12:00:00"] * 12,
            }
        )

        result = self.load_csv(source)

        expected_defaults = {
            "platform": "Marketplace",
            "brand": "Unknown Brand",
            "category": "Uncategorized",
            "event_type": "view",
            "seller": "Unknown Seller",
        }
        for column, default in expected_defaults.items():
            self.assertEqual(result[column].tolist(), [default] * len(source))

    def test_existing_values_are_preserved_and_nulls_are_filled(self) -> None:
        source = pd.DataFrame(
            {
                "price": [19.99] * 12,
                "event_time": ["2025-01-01T12:00:00"] * 12,
                "platform": ["eBay", None] * 6,
                "brand": ["Acme", None] * 6,
                "category": ["audio", None] * 6,
                "event_type": ["purchase", None] * 6,
                "seller": ["Store A", None] * 6,
            }
        )

        result = self.load_csv(source)

        expected = {
            "platform": ("eBay", "Marketplace"),
            "brand": ("Acme", "Unknown Brand"),
            "category": ("audio", "Uncategorized"),
            "event_type": ("purchase", "view"),
            "seller": ("Store A", "Unknown Seller"),
        }
        for column, values in expected.items():
            self.assertEqual(result[column].iloc[:2].tolist(), list(values))


if __name__ == "__main__":
    unittest.main()
