"""Fit the saved thrust-lapse grid as a function of Mach and ISA density ratio.

Run from model #3: python "engine sim/fit_lapse_surface.py" --preset p650
This produces fit artifacts only; it does not change mission propulsion inputs.
"""
import argparse
import hashlib
import json
from pathlib import Path
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE / "py-engine-sim" / "src"))
from enginesim import FlightCondition, TurbojetConfig, evaluate_turbojet, isa

TERMS = ["M", "M^2", "M^3", "ln(sigma)", "M*ln(sigma)",
         "M^2*ln(sigma)", "ln(sigma)^2", "M*ln(sigma)^2"]
EQUATION = "L = exp(a1*M + a2*M^2 + a3*M^3) * sigma^(b0 + b1*M + b2*M^2 + (c0 + c1*M)*ln(sigma))"


def basis(mach, log_sigma):
    m, x = np.broadcast_arrays(np.asarray(mach, dtype=float), np.asarray(log_sigma, dtype=float))
    return np.stack([m, m*m, m**3, x, m*x, m*m*x, x*x, m*x*x], axis=-1)


def fit_surface(altitudes, mach, lapse):
    """Uniformly weight saved grid points, minimizing squared log-lapse error.

    No intercept: sea-level static lapse is constrained to exactly one.
    """
    altitudes, mach, lapse = np.asarray(altitudes), np.asarray(mach), np.asarray(lapse)
    if (altitudes.ndim != 1 or mach.ndim != 1 or lapse.shape != (len(altitudes), len(mach))
            or not np.all(np.isfinite(lapse)) or np.any(lapse <= 0)):
        raise ValueError("expected a positive finite lapse grid with rows=altitude, columns=Mach")
    sigma = np.array([isa(float(h)).density_slug_ft3 / isa(0).density_slug_ft3 for h in altitudes])
    matrix = basis(mach[None, :], np.log(sigma[:, None])).reshape(-1, len(TERMS))
    coefficients, _, rank, _ = np.linalg.lstsq(matrix, np.log(lapse).ravel(), rcond=None)
    if rank != len(TERMS):
        raise ValueError("map does not independently constrain all surface coefficients")
    return coefficients


def predict_lapse(fit, altitude_ft, mach):
    """Evaluate a saved fit within its domain; scalar or broadcastable arrays."""
    h, m = np.broadcast_arrays(np.asarray(altitude_ft, dtype=float), np.asarray(mach, dtype=float))
    bounds = fit["domain"]
    if (not np.all(np.isfinite(h)) or not np.all(np.isfinite(m))
            or np.any(h < bounds["altitude_ft"][0]) or np.any(h > bounds["altitude_ft"][1])
            or np.any(m < bounds["mach"][0]) or np.any(m > bounds["mach"][1])):
        raise ValueError("lapse fit inputs must be finite and inside the saved altitude/Mach domain")
    sigma = np.array([isa(float(z)).density_slug_ft3 / isa(0).density_slug_ft3 for z in h.ravel()]).reshape(h.shape)
    return np.exp(basis(m, np.log(sigma)) @ np.asarray(fit["coefficients"]))


def error_summary(predicted, reference, altitudes, mach):
    relative = predicted / reference - 1
    i, j = np.unravel_index(np.argmax(np.abs(relative)), relative.shape)
    return {"max_abs_relative_error": float(np.max(np.abs(relative))),
            "rms_relative_error": float(np.sqrt(np.mean(relative**2))),
            "worst_altitude_ft": float(altitudes[i]), "worst_mach": float(mach[j]),
            "worst_signed_relative_error": float(relative[i, j])}


def validate_midpoints(fit, metadata):
    """Check between training points against the cycle configuration saved with the map."""
    h = np.asarray(metadata["altitude_ft"])
    m = np.asarray(metadata["mach"])
    h, m = (h[:-1] + h[1:]) / 2, (m[:-1] + m[1:]) / 2
    engine = TurbojetConfig(**metadata["engine_config"])
    reference = evaluate_turbojet(engine, FlightCondition()).net_thrust_lbf
    values = np.array([[evaluate_turbojet(engine, FlightCondition(float(z), float(v))).net_thrust_lbf / reference
                        for v in m] for z in h])
    return error_summary(predict_lapse(fit, h[:, None], m[None, :]), values, h, m)


def diagnostic_plot(directory, h, m, actual, predicted, fit):
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.5), layout="constrained")
    error = 100 * (predicted / actual - 1)
    limit = max(float(np.abs(error).max()), 0.01)
    filled = axes[0].contourf(m, h / 1000, error, levels=np.linspace(-limit, limit, 19), cmap="RdBu_r")
    fig.colorbar(filled, ax=axes[0], label="Fit / cycle-grid lapse − 1 [%]")
    axes[0].set(xlabel="Mach number", ylabel="Geometric altitude (1,000 ft)", title="Surface-fit error")
    for target, color in zip([0, 0.5, 1, 1.5], ["#2764a5", "#e6842a", "#329052", "#8b5ba5"]):
        j = int(np.argmin(abs(m - target)))
        axes[1].plot(actual[:, j], h / 1000, color=color, label=f"M {m[j]:g}")
        axes[1].plot(predicted[:, j], h / 1000, "--", color=color)
    axes[1].set(xlabel="Thrust lapse T/T_SLS", ylabel="Geometric altitude (1,000 ft)",
                title="Cycle grid (solid) and surface fit (dashed)")
    axes[1].legend(fontsize=8)
    axes[1].grid(alpha=0.25)
    maximum = 100 * fit["training_grid_error"]["max_abs_relative_error"]
    fig.suptitle(f"{fit['preset'].upper()} screening lapse fit | maximum grid error {maximum:.2f}%")
    fig.savefig(directory / "lapse_fit_check.png", dpi=160, bbox_inches="tight", pad_inches=0.08)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--preset", choices=["p650", "p1000"], default="p650")
    parser.add_argument("--map-dir", type=Path)
    args = parser.parse_args()
    directory = args.map_dir or (HERE / "plots" if args.preset == "p1000" else HERE / "plots" / args.preset)
    grid_path, metadata_path = directory / "lapse_grid.csv", directory / "metadata.json"
    metadata = json.loads(metadata_path.read_text())
    if metadata["preset"] != args.preset or metadata["throttle"] != 1.0:
        parser.error("map metadata must match the selected preset and full throttle")
    h, m = np.asarray(metadata["altitude_ft"]), np.asarray(metadata["mach"])
    actual = np.loadtxt(grid_path, delimiter=",")
    coefficients = fit_surface(h, m, actual)
    fit = {
        "preset": args.preset, "equation": EQUATION, "terms": TERMS,
        "coefficient_names": ["a1", "a2", "a3", "b0", "b1", "b2", "c0", "c1"],
        "coefficients": coefficients.tolist(),
        "sigma_definition": "ISA density at geometric altitude_ft / ISA sea-level density",
        "domain": {"altitude_ft": [float(h.min()), float(h.max())], "mach": [float(m.min()), float(m.max())]},
        "method": "Unweighted linear least squares in log lapse; exact L(0 ft, Mach 0)=1",
        "normalization": metadata["reference_condition"],
        "reference_thrust_lbf": metadata["reference_result"]["net_thrust_lbf"],
        "engine_config": metadata["engine_config"],
        "source_sha256": {p.name: hashlib.sha256(p.read_bytes()).hexdigest() for p in (grid_path, metadata_path)},
        "scope": metadata["scope"], "limitations": metadata["limitations"],
    }
    predicted = predict_lapse(fit, h[:, None], m[None, :])
    fit["training_grid_error"] = error_summary(predicted, actual, h, m)
    fit["midpoint_cycle_error"] = validate_midpoints(fit, metadata)
    design = metadata["design_point_result"]
    exact = design["net_thrust_lbf"] / fit["reference_thrust_lbf"]
    fitted = float(predict_lapse(fit, design["altitude_ft"], design["mach"]))
    fit["design_point"] = {"altitude_ft": design["altitude_ft"], "mach": design["mach"],
                           "cycle_lapse": exact, "fitted_lapse": fitted, "relative_error": fitted / exact - 1}
    (directory / "lapse_fit.json").write_text(json.dumps(fit, indent=2, allow_nan=False) + "\n")
    diagnostic_plot(directory, h, m, actual, predicted, fit)
    print(EQUATION)
    for name, value in zip(fit["coefficient_names"], coefficients):
        print(f"{name} = {value:.10f}")
    for key in ("training_grid_error", "midpoint_cycle_error"):
        result = fit[key]
        print(f"{key}: maximum {100*result['max_abs_relative_error']:.3f}%, RMS {100*result['rms_relative_error']:.3f}%")
    print(f"Design point: grid/cycle {exact:.6f}, fitted {fitted:.6f}")
    print(f"Saved {directory / 'lapse_fit.json'} and lapse_fit_check.png; mission settings unchanged.")


if __name__ == "__main__":
    main()
