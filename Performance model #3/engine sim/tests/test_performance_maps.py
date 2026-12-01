"""Map normalization, coordinate/units bookkeeping, and saved-data checks.

Requires numpy, matplotlib and pytest in addition to the engine package.
"""
import csv
import importlib.util
import json
from pathlib import Path

import numpy as np
import pytest

HERE = Path(__file__).resolve().parents[1]
spec = importlib.util.spec_from_file_location("lapse_contour", HERE / "lapse_contour.py")
maps = importlib.util.module_from_spec(spec)
spec.loader.exec_module(maps)


@pytest.mark.parametrize("preset", ["p650", "p1000"])
def test_normalization_axes_and_fuel_accounting(preset):
    engine = maps.PRESETS[preset]()
    altitudes, mach = [0, 17000, 50000], [0, 0.5, 1, 1.5]
    reference, grids = maps.performance_grid(engine, altitudes, mach)
    assert grids["lapse"].shape == (3, 4)
    assert grids["lapse"][0, 0] == pytest.approx(1)
    np.testing.assert_allclose(grids["lapse"] * reference.net_thrust_lbf, grids["thrust_lbf"])
    np.testing.assert_allclose(grids["tsfc_lbm_lbf_h"] * grids["thrust_lbf"] / 3600,
                               grids["fuel_flow_lbm_s"])
    design = maps.evaluate_turbojet(engine, maps.FlightCondition(17000, 1))
    assert grids["thrust_lbf"][1, 2] == pytest.approx(design.net_thrust_lbf)


def test_saved_data_coordinates_and_provenance(tmp_path):
    engine = maps.PRESETS["p650"]()
    altitudes, mach = [0, 17000], [0, 1]
    reference, grids = maps.performance_grid(engine, altitudes, mach)
    design = maps.evaluate_turbojet(engine, maps.FlightCondition(17000, 1))
    maps.save_data(tmp_path, engine, "p650", altitudes, mach, reference, grids, design)
    metadata = json.loads((tmp_path / "metadata.json").read_text())
    assert metadata["engine_config"]["name"] == engine.name
    assert metadata["altitude_ft"] == altitudes
    assert metadata["mach"] == mach
    for field, filename in metadata["grid_files"].items():
        np.testing.assert_allclose(np.loadtxt(tmp_path / filename, delimiter=","), grids[field])
    with (tmp_path / "performance_map.csv").open() as stream:
        rows = list(csv.DictReader(stream))
    assert len(rows) == 4
    assert float(rows[-1]["altitude_ft"]) == 17000
    assert float(rows[-1]["mach"]) == 1
    assert float(rows[-1]["thrust_lbf"]) == pytest.approx(design.net_thrust_lbf)


def test_p1000_legacy_mission_grid_still_matches_cycle():
    legacy = np.loadtxt(HERE / "plots" / "lapse_grid.csv", delimiter=",")
    _, grids = maps.performance_grid(maps.PRESETS["p1000"](), [0, 20000, 50000], [0, 1, 1.5])
    np.testing.assert_allclose(grids["lapse"], legacy[np.ix_([0, 40, 100], [0, 40, 60])], rtol=1e-10)
