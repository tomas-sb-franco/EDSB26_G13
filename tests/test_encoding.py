import unittest
import pandas as pd

from src.c_features.encoding import fit_encoder, apply_encoder


class TestEncoding(unittest.TestCase):

    def setUp(self):

        self.df = pd.DataFrame(
            {
                "Gender": ["Male", "Female", "Male"],
                "Contract": ["Month-to-Month", "One Year", "Two Year"],
            }
        )

    def test_fit_returns_dictionary(self):

        encoder_info = fit_encoder(self.df)

        self.assertIsInstance(encoder_info, dict)

    def test_apply_keeps_row_count(self):

        encoder, encoded_cols = fit_encoder(self.df)

        transformed = apply_encoder(self.df, encoder, encoded_cols)

        self.assertEqual(len(transformed), len(self.df))

        transformed = apply_encoder(self.df, encoder, encoded_cols)

        self.assertFalse(transformed.select_dtypes(include="object").any().any())
