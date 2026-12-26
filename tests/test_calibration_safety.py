from __future__ import annotations

import sys
import unittest
from pathlib import Path

import numpy as np


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from train import IdentityCalibrator, make_calibrator  # noqa: E402


class CalibrationSafetyTests(unittest.TestCase):
    def test_calibration_disabled_returns_identity(self) -> None:
        calibrator = make_calibrator(
            {"calibration": {"enabled": False}},
            np.asarray([0, 1], dtype=int),
        )
        self.assertIsInstance(calibrator, IdentityCalibrator)
        np.testing.assert_allclose(
            calibrator.predict(np.asarray([0.2, 0.8])),
            np.asarray([0.2, 0.8]),
        )

    def test_validation_fitted_calibration_fails_closed(self) -> None:
        for method in ("sigmoid", "isotonic"):
            with self.subTest(method=method):
                config = {"calibration": {"enabled": True, "method": method}}
                with self.assertRaisesRegex(ValueError, "validation labels"):
                    make_calibrator(config, np.asarray([0, 1, 0, 1], dtype=int))

    def test_enabled_calibration_is_rejected_even_for_single_class_validation(self) -> None:
        config = {"calibration": {"enabled": True, "method": "sigmoid"}}
        with self.assertRaisesRegex(ValueError, "validation labels"):
            make_calibrator(config, np.asarray([0, 0, 0], dtype=int))


if __name__ == "__main__":
    unittest.main()
