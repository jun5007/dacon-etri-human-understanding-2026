import sys
import unittest
from pathlib import Path
import pandas as pd
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/"src"))
from feature_builder import make_unique_names, normalize_columns, standardize_key_frame

class FeatureIntegrityTests(unittest.TestCase):
    def test_collision_with_existing_suffix_is_unique(self):
        names=["a","a_1","a","a!","a_1","a_2"]
        actual=make_unique_names(names)
        self.assertEqual(len(set(actual)),len(names))
        self.assertEqual(make_unique_names(names),actual)

    def test_header_normalization_rejects_duplicate(self):
        with self.assertRaises(ValueError):
            normalize_columns(pd.DataFrame([[1,2]],columns=["x"," x "]))

    def test_label_or_sample_invalid_keys_fail_not_drop(self):
        for subject,date in [(None,"2025-01-01"),("","2025-01-01"),("S","invalid")]:
            with self.subTest(subject=subject,date=date),self.assertRaises(ValueError):
                standardize_key_frame(pd.DataFrame({"subject_id":[subject],"lifelog_date":[date]}))

    def test_valid_key_keeps_row(self):
        out=standardize_key_frame(pd.DataFrame({"subject_id":["S"],"lifelog_date":["2025-01-02"]}))
        self.assertEqual(len(out),1)
        self.assertEqual(out.iloc[0].lifelog_date,"2025-01-02")
