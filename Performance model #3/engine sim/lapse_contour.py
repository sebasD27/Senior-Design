"""Generate full-throttle screening contours and numerical maps.

Run from model #3: python "engine sim/lapse_contour.py" --preset p650
P650 outputs go to plots/p650; the default P1000 retains its legacy plots path.
"""
import argparse
import csv
from dataclasses import asdict
import json
from pathlib import Path
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE / "py-engine-sim" / "src"))
from enginesim.presets import p1000_like, p650_like
from enginesim.turbojet import FlightCondition, evaluate_turbojet

PRESETS = {"p1000": p1000_like, "p650": p650_like}
FIELDS = {
    "thrust_lbf": "net_thrust_lbf",
    "tsfc_lbm_lbf_h": "specific_fuel_consumption_lbm_lbf_h",
    "fuel_flow_lbm_s": "fuel_flow_lbm_s",
    "airflow_lbm_s": "airflow_lbm_s",
}
FILES = {"lapse": "lapse_grid.csv", "tsfc_lbm_lbf_h": "tsfc_grid.csv",
         "thrust_lbf": "thrust_grid.csv", "fuel_flow_lbm_s": "fuel_flow_grid.csv",
         "airflow_lbm_s": "airflow_grid.csv"}


def performance_grid(engine, altitudes_ft, mach_numbers):
    """Rows are altitude, columns are Mach; reference is the same engine at SLS."""
    reference = evaluate_turbojet(engine, FlightCondition(), throttle=1.0)
    if not np.isfinite(reference.net_thrust_lbf) or reference.net_thrust_lbf <= 0:
        raise ValueError("sea-level static reference thrust must be positive and finite")
    grids = {key: np.empty((len(altitudes_ft), len(mach_numbers))) for key in FIELDS}
    for i, altitude in enumerate(altitudes_ft):
        for j, mach in enumerate(mach_numbers):
            try:
                result = evaluate_turbojet(engine, FlightCondition(float(altitude), float(mach)), throttle=1.0)
            except ValueError as error:
                raise ValueError(f"{engine.name}, h={altitude:g} ft, M={mach:g}: {error}") from error
            for key, attribute in FIELDS.items():
                grids[key][i, j] = getattr(result, attribute)
    for key, values in grids.items():
        if not np.all(np.isfinite(values)) or np.any(values <= 0):
            raise ValueError(f"{key}: map contains nonpositive or nonfinite values")
    grids["lapse"] = grids["thrust_lbf"] / reference.net_thrust_lbf
    return reference, grids


def save_data(output_dir, engine, preset, altitudes, mach, reference, grids, design):
    """Save grids, a table with explicit coordinates, and model provenance."""
    output_dir.mkdir(parents=True, exist_ok=True)
    for key, filename in FILES.items():
        np.savetxt(output_dir / filename, grids[key], delimiter=",",
                   header=f"{key}; rows=altitude_ft; columns=mach; axes and assumptions in metadata.json")
    with (output_dir / "performance_map.csv").open("w", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(["altitude_ft", "mach", *grids])
        for i, altitude in enumerate(altitudes):
            for j, speed in enumerate(mach):
                writer.writerow([altitude, speed, *(values[i, j] for values in grids.values())])
    metadata = {
        "preset": preset, "engine_config": asdict(engine), "throttle": 1.0,
        "altitude_ft": list(map(float, altitudes)), "mach": list(map(float, mach)),
        "grid_orientation": "rows=altitude_ft, columns=mach", "grid_files": FILES,
        "reference_condition": {"altitude_ft": 0.0, "mach": 0.0, "throttle": 1.0},
        "reference_result": reference.as_dict(), "design_point_result": design.as_dict(),
        "lapse_definition": "net_thrust_lbf / reference_result.net_thrust_lbf",
        "scope": "Screening cycle; constant preset inlet recovery; before separate mission installation factor.",
        "limitations": "Static calibration only; no validated altitude/Mach or compressor/ECU map. Full-throttle TSFC is not a part-throttle fuel map.",
    }
    (output_dir / "metadata.json").write_text(json.dumps(metadata, indent=2, allow_nan=False) + "\n")


def contour(mach, altitudes, values, title, colorbar, path, cmap, engine, design, value):
    fig, ax = plt.subplots(figsize=(9, 6))
    filled = ax.contourf(mach, altitudes / 1000, values, levels=14, cmap=cmap)
    lines = ax.contour(mach, altitudes / 1000, values, levels=filled.levels,
                       colors="k", linewidths=0.5, alpha=0.6)
    ax.clabel(lines, fmt="%.2f", fontsize=8)
    fig.colorbar(filled, ax=ax, label=colorbar)
    ax.plot(design.mach, design.altitude_ft / 1000, "*", color="white", markeredgecolor="black",
            ms=14, label=f"M {design.mach:g}, {design.altitude_ft:,.0f} ft: {value:.3f}")
    ax.set(xlabel="Mach number", ylabel="Geometric altitude (1,000 ft)", title=title)
    ax.legend(loc="upper right", fontsize=8)
    fig.text(0.5, 0.02, f"Screening model | full throttle | inlet recovery {engine.inlet_pressure_recovery:.2f} | flight predictions unvalidated",
             ha="center", fontsize=8)
    fig.tight_layout(rect=(0, 0.04, 1, 1))
    fig.savefig(path, dpi=160, bbox_inches="tight", pad_inches=0.08)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--preset", choices=PRESETS, default="p1000")
    parser.add_argument("--output-dir", type=Path)
    parser.add_argument("--design-altitude-ft", type=float, default=17000.0)
    parser.add_argument("--design-mach", type=float, default=1.0)
    args = parser.parse_args()
    if not (0 <= args.design_altitude_ft <= 50000 and 0 <= args.design_mach <= 1.5):
        parser.error("design marker must lie within 0-50,000 ft and Mach 0-1.5")
    engine = PRESETS[args.preset]()
    output = args.output_dir or (HERE / "plots" if args.preset == "p1000" else HERE / "plots" / args.preset)
    altitudes, mach = np.linspace(0, 50000, 101), np.linspace(0, 1.5, 61)
    reference, grids = performance_grid(engine, altitudes, mach)
    design = evaluate_turbojet(engine, FlightCondition(args.design_altitude_ft, args.design_mach))
    save_data(output, engine, args.preset, altitudes, mach, reference, grids, design)
    design_lapse = design.net_thrust_lbf / reference.net_thrust_lbf
    contour(mach, altitudes, grids["lapse"],
            f"{engine.name}\n" + rf"Thrust lapse $T/T_{{\mathrm{{SLS}}}}$ ($T_{{\mathrm{{SLS}}}}$ = {reference.net_thrust_lbf:.1f} lbf)",
            "Thrust lapse", output / "lapse_contour.png", "viridis", engine, design, design_lapse)
    contour(mach, altitudes, grids["tsfc_lbm_lbf_h"], f"{engine.name}\nThrust-specific fuel consumption",
            "TSFC [lbm/(lbf h)]", output / "tsfc_contour.png", "magma", engine, design,
            design.specific_fuel_consumption_lbm_lbf_h)
    print(f"{engine.name}; full throttle; constant inlet recovery {engine.inlet_pressure_recovery:.2f}")
    print(f"SLS: thrust {reference.net_thrust_lbf:.3f} lbf; TSFC {reference.specific_fuel_consumption_lbm_lbf_h:.4f} lbm/(lbf h)")
    print(f"M {design.mach:g}, {design.altitude_ft:,.0f} ft: thrust {design.net_thrust_lbf:.3f} lbf; lapse {design_lapse:.4f}; TSFC {design.specific_fuel_consumption_lbm_lbf_h:.4f} lbm/(lbf h)")
    print(f"Saved contours, grids, performance_map.csv and metadata.json to {output}")


if __name__ == "__main__":
    main()
