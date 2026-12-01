"""Regression recovery, fit accuracy, normalization and domain enforcement."""
import importlib.util
import json
from pathlib import Path

import numpy as np
import pytest

HERE = Path(__file__).resolve().parents[1]
spec = importlib.util.spec_from_file_location("fit_lapse_surface", HERE / "fit_lapse_surface.py")
surface = importlib.util.module_from_spec(spec)
spec.loader.exec_module(surface)


def test_recovers_known_surface():
    coefficients = [-0.7, 1.1, -0.35, 0.88, -0.18, -0.06, -0.04, -0.08]
    h, m = np.linspace(0, 50000, 11), np.linspace(0, 1.5, 9)
    fit = {"coefficients": coefficients, "domain": {"altitude_ft": [0, 50000], "mach": [0, 1.5]}}
    values = surface.predict_lapse(fit, h[:, None], m[None, :])
    np.testing.assert_allclose(surface.fit_surface(h, m, values), coefficients, atol=1e-12)


def test_saved_p650_fit_against_source_grid():
    directory = HERE / "plots" / "p650"
    fit = json.loads((directory / "lapse_fit.json").read_text())
    metadata = json.loads((directory / "metadata.json").read_text())
    actual = np.loadtxt(directory / "lapse_grid.csv", delimiter=",")
    prediction = surface.predict_lapse(fit, np.array(metadata["altitude_ft"])[:, None],
                                        np.array(metadata["mach"])[None, :])
    assert np.max(abs(prediction / actual - 1)) < 0.023
    assert surface.predict_lapse(fit, 0, 0) == pytest.approx(1, abs=1e-14)
    assert float(surface.predict_lapse(fit, 17000, 1)) == pytest.approx(0.7363698846, rel=0.001)


@pytest.mark.parametrize("h,m", [(-1, 0), (50001, 1), (0, -0.01), (0, 1.51), (float("nan"), 1), (0, float("inf"))])
def test_rejects_extrapolation_and_nonfinite_inputs(h, m):
    fit = {"coefficients": [0] * 8, "domain": {"altitude_ft": [0, 50000], "mach": [0, 1.5]}}
    with pytest.raises(ValueError, match="domain"):
        surface.predict_lapse(fit, h, m)


def test_rejects_nonpositive_map_and_rank_deficient_samples():
    with pytest.raises(ValueError, match="positive finite"):
        surface.fit_surface([0, 10000], [0, 1], np.zeros((2, 2)))
    with pytest.raises(ValueError, match="independently constrain"):
        surface.fit_surface([0, 10000], [0, 1], np.ones((2, 2)))
