"""Reference-point calibration and public preset selection."""

import json
import math

import pytest

from enginesim import FlightCondition, evaluate_turbojet, p650_like
from enginesim.cli import main
from enginesim.units import LBF_TO_N, LBM_TO_KG


def test_p650_static_calibration():
    result = evaluate_turbojet(p650_like(), FlightCondition())
    assert result.net_thrust_lbf * LBF_TO_N == pytest.approx(650.0, rel=1e-8)
    assert result.airflow_lbm_s * LBM_TO_KG == pytest.approx(1.29, rel=1e-8)
    # Independent check: fuel was not a fitted target. Density is assumed.
    assert result.fuel_flow_lbm_s * LBM_TO_KG == pytest.approx(2.009 * 0.80 / 60, rel=0.01)


@pytest.mark.parametrize("altitude,mach", [(0, 0.5), (17000, 1), (36000, 1), (50000, 1.5)])
def test_p650_flight_screening(altitude, mach):
    result = evaluate_turbojet(p650_like(), FlightCondition(altitude, mach))
    assert result.net_thrust_lbf > 0
    assert result.fuel_flow_lbm_s > 0
    assert math.isfinite(result.specific_fuel_consumption_lbm_lbf_h)


@pytest.mark.parametrize("args,name", [
    ([], "P1000-like"),
    (["--preset", "p1000"], "P1000-like"),
    (["--preset", "p650", "--altitude-ft", "17000", "--mach", "1", "--pretty"], "P650-PRO-S-R-like"),
])
def test_cli_preset_selection(monkeypatch, capsys, args, name):
    monkeypatch.setattr("sys.argv", ["py-engine-sim", *args])
    main()
    result = json.loads(capsys.readouterr().out)
    assert result["name"].startswith(name)
    assert result["net_thrust_lbf"] > 0
