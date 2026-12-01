import unittest
import pandas as pd

from src.c_transformers.encoding import fit_encoding, apply_encoding
from src.z_config.transformers import CARDINALITY_THRESHOLD, MIN_FREQUENCY


class TestEncoding(unittest.TestCase):

    def setUp(self):
        """
        Creates a small dataset before each test.
        """

        self.df = pd.DataFrame(
            {
                "Female": [0, 1, 0],
                "Contract": ["Month-to-Month", "One Year", "Two Year"],
            }
        )

    def test_fit_returns_encoder_and_columns(self):
        """
        fit_encoding should return:
        - a fitted encoder
        - a list of encoded columns
        """

        encoder, encoded_cols = fit_encoding(
            self.df, max_cardinality=CARDINALITY_THRESHOLD, frequency=MIN_FREQUENCY
        )

        self.assertIsNotNone(encoder)

        self.assertIsInstance(
            encoded_cols,
            list,
        )

        self.assertGreater(
            len(encoded_cols),
            0,
        )

    def test_apply_keeps_row_count(self):
        """
        Encoding must not remove rows.
        """

        encoder, encoded_cols = fit_encoding(
            self.df, max_cardinality=CARDINALITY_THRESHOLD, frequency=MIN_FREQUENCY
        )

        transformed = apply_encoding(
            self.df,
            encoder,
            encoded_cols,
        )

        self.assertEqual(
            len(transformed),
            len(self.df),
        )

    def test_apply_removes_original_encoded_columns(self):
        """
        Original categorical columns selected for encoding
        should be removed after One-Hot Encoding.
        """

        encoder, encoded_cols = fit_encoding(
            self.df, max_cardinality=CARDINALITY_THRESHOLD, frequency=MIN_FREQUENCY
        )

        transformed = apply_encoding(
            self.df,
            encoder,
            encoded_cols,
        )

        for col in encoded_cols:
            self.assertNotIn(
                col,
                transformed.columns,
            )

    def test_apply_creates_new_encoded_columns(self):
        """
        One-Hot Encoding should generate new columns.
        """

        encoder, encoded_cols = fit_encoding(
            self.df, max_cardinality=CARDINALITY_THRESHOLD, frequency=MIN_FREQUENCY
        )

        transformed = apply_encoding(
            self.df,
            encoder,
            encoded_cols,
        )

        generated_columns = encoder.get_feature_names_out()

        for col in generated_columns:
            self.assertIn(
                col,
                transformed.columns,
            )

    def test_shape_after_encoding(self):
        """
        Number of rows should stay the same and
        encoded dataset should contain more columns.
        """

        encoder, encoded_cols = fit_encoding(
            self.df, max_cardinality=CARDINALITY_THRESHOLD, frequency=MIN_FREQUENCY
        )

        transformed = apply_encoding(
            self.df,
            encoder,
            encoded_cols,
        )

        self.assertEqual(
            transformed.shape[0],
            self.df.shape[0],
        )

        self.assertGreater(
            transformed.shape[1],
            self.df.shape[1] - len(encoded_cols),
        )


if __name__ == "__main__":
    unittest.main()
