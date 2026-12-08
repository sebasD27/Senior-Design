"""Temporary P650 sizing study for the dash-altitude/weight comparison table.

Purpose
-------
Bridge the new P650 engine-simulation lapse fit into Performance model #3's
existing aircraft optimizer without permanently integrating it into that model.
This is temporary sizing code: every altitude is a fresh aircraft weight/geometry
optimization, not just a thrust lookup or a rescaling of old P1000 results.
The intended destination is the sizing level of the next performance model.

What changes during this study
------------------------------
* Read the baseline mission, aero/weight assumptions and q_max from inputs.py.
* Substitute the P650 fitted lapse for dash, climb and acceleration in memory.
* Apply the requested (installed thrust - drag) / drag margin at dash AND along
  climb/acceleration. The core already applies a path margin, but only T >= D
  at steady dash, so this wrapper adds the explicit dash-margin constraint.
* Search fixed altitudes on a 1,000-ft grid, retaining the dynamic-pressure limit.
  A 150-lb optimization cap allows overweight designs to be examined; the table
  still accepts only checked designs below 55 lb.

Scope and interpretation
------------------------
Catalogue TSFC, mission fuel equations, aerodynamics, structural estimates and
packaging constraints remain those of model #3. Fuel totals can still change
because new available thrust changes climb/acceleration time. The engine-sim
TSFC grid is NOT integrated here. The saved lapse fit represents full throttle
and constant 0.96 recovery; the baseline's separate installation factor is 0.97.
Results are the lowest successful sampled altitudes, not continuous-altitude
optima. Inspect saved trial diagnostics where lower-altitude solves failed.

Integration into the next performance model
-------------------------------------------
Move engine-specific performance selection into the normal propulsion/sizing
interface (engine_choice / mission_path equivalents), replacing the temporary
function substitution below. Define dash and path margins explicitly, preserve
the thrust-reference normalization, and decide how fuel/TSFC will be modeled.
This wrapper handles fixed-altitude sizing only; a free-altitude symbolic model
needs a compatible lapse formulation or an outer altitude search. Carry over
the result checks/provenance and validate against this study before retiring it.

Run from model #3: python "engine sim/p650_dash_table.py"
Requires the mission dependencies and an available IPOPT executable on PATH
(or --backend cvxopt). Outputs are isolated under plots/p650/dash_table/.
Core sizing source files are never edited; the in-memory changes are restored
on exit from the context manager, including when an exception is raised.
"""
import argparse
import contextlib
import csv
from dataclasses import asdict, replace
import hashlib
import json
import math
from pathlib import Path
import sys
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

HERE = Path(__file__).resolve().parent
CORE = HERE.parent / "weigth closure"
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(CORE))
import lcsolver
import inputs
import mission_path
import mission_sim
import missionsweep
from fit_lapse_surface import predict_lapse
from engine_choice import catalogue_engine
from mission_atmosphere import atmosphere_at_altitude

# Each tuple is (dash Mach, minimum thrust margin, dash duration in seconds).
# Solve unique cases once; render_table repeats the duplicate row from the slide.
CASES = [(1.00, .15, 5), (1.02, .05, 5), (1.03, .05, 5),
         (1.05, .05, 5), (1.05, .05, 8)]


def json_safe(value):
    """Represent unbounded input limits explicitly without nonstandard JSON numbers."""
    if isinstance(value, dict):
        return {k: json_safe(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [json_safe(v) for v in value]
    if isinstance(value, float) and not math.isfinite(value):
        return str(value)
    return value


@contextlib.contextmanager
def p650_lapse(fit):
    """Temporary integration adapter, confined to this study's Python process.

    These modules import their own references to thrust_lapse, so all three
    references must be replaced for sizing, path calculations and post-solve
    checks to use the same propulsion model. This mutates module state: keep
    it inside this standalone process, not shared concurrent engine studies.
    The next model should use explicit engine-performance selection instead.
    """
    modules = [mission_path, mission_sim, missionsweep]
    old = [module.thrust_lapse for module in modules]
    def lapse(m, altitude, mach):
        if m.engine_model != "P650-PRO-S-R" or m.lapse_override is not None:
            raise ValueError("study requires P650 with no lapse override")
        # The fit uses calculated SLS thrust (146.1258 lbf), while the core
        # multiplies lapse by rounded catalogue thrust (146.1 lbf). This ratio
        # preserves T = fit_reference * fitted_lapse when the core multiplies
        # by catalogue thrust. eta_inst is applied separately, exactly once.
        return float(predict_lapse(fit, altitude, mach)) * fit["reference_thrust_lbf"] / catalogue_engine(m.engine_model).thrust
    try:
        for module in modules:
            module.thrust_lapse = lapse
        yield
    finally:
        # Restore functions even if building/solving a case raises an exception.
        for module, original in zip(modules, old):
            module.thrust_lapse = original


def solve_case(altitude, mission, seed, backend):
    """Reuse the fixed-engine aircraft optimizer and add the study's dash margin.

    Geometry and fuel remain optimization variables; engine catalogue data is
    fixed. The P650 lapse adapter must be active while building and checking
    the model. No core equations are rewritten on disk.
    """
    model = mission_sim.build_mission(altitude, mission)
    v = model.variables
    # A 5% request means available >= 1.05 * D. This is available full-throttle
    # thrust reserve, not a command to burn fuel at 105% of steady-dash demand.
    # Existing dash fuel accounting continues to use T_seg from the core model.
    available = mission.eta_inst * mission_path.thrust_lapse(mission, altitude, mission.M) * v["T_SL"]
    model.formulation.ConstraintList([available >= (1 + mission.accel_margin) * v["D"]])
    for name, value in (seed or {}).items():
        if name in v and isinstance(value, (int, float)) and math.isfinite(value) and value > 0:
            v[name].set_value(float(value))
    solver = "ipopt-convex" if backend == "ipopt" else "cvxopt"
    solution = lcsolver.solve(model.formulation, solver=solver, sensitivities=False)
    # Retain the core's original-equation residual and path fuel/time checks;
    # then independently check the added margin and the study's q constraint.
    state = mission_sim.solution_state(model, solution)
    thrust = float(mission.eta_inst * state["T_SL"] * state["lapse"])
    state["installed_thrust_lbf"] = thrust
    state["dash_thrust_margin"] = thrust / state["D"] - 1
    state["dash_q_psf"] = .5 * state["rho"] * (mission.M * state["a"])**2
    if state["dash_thrust_margin"] < mission.accel_margin - 1e-6:
        raise ValueError("explicit dash margin failed independent verification")
    if state["dash_q_psf"] > mission.q_max * (1 + 1e-9):
        raise ValueError("dynamic-pressure limit failed independent verification")
    return state


def run(mission, step, backend):
    """Search fixed dash altitudes; return the lowest checked sample under 55 lb.

    q-limited samples are excluded before solving. Keep overweight solutions
    and failed-solve diagnostics so the reported boundary can be reviewed.
    Nearby successful designs supply starting guesses, not new constraints.
    """
    records = []
    seed = None
    # Ascending search means the first accepted sub-55-lb result is the lowest sampled altitude.
    for h in range(0, 50001, step):
        atm = atmosphere_at_altitude(h)
        q = .5 * atm.density_slug_ft3 * (mission.M * atm.speed_of_sound_ft_s)**2
        if q > mission.q_max:
            continue
        print(f"SOLVE M={mission.M:g}, margin={mission.accel_margin:.0%}, dash={mission.t_super:g}s, h={h}", flush=True)
        try:
            state = solve_case(h, mission, seed, backend)
            seed = state
            records.append({"altitude_ft": h, "status": "solved", "state": state})
            print(f"  W={state['W_TO']:.4f} lb; D={state['D']:.3f}; T={state['installed_thrust_lbf']:.3f}; margin={state['dash_thrust_margin']:.3%}", flush=True)
            if state["W_TO"] < 55:
                best = state
                # A failed numerical solve is not proof of infeasibility. Retry lower
                # samples from a checked nearby design before claiming the minimum.
                retry_seed = state
                for record in reversed(records[:-1]):
                    if record["status"] == "solved":
                        retry_seed = record["state"]
                        continue
                    print(f"RETRY lower altitude {record['altitude_ft']} from nearby design", flush=True)
                    try:
                        recovered = solve_case(record["altitude_ft"], mission, retry_seed, backend)
                        record.update(status="solved", state=recovered, recovered_from_nearby_start=True)
                        record.pop("error", None)
                        retry_seed = recovered
                        print(f"  recovered W={recovered['W_TO']:.4f} lb", flush=True)
                        if recovered["W_TO"] < 55:
                            best = recovered
                    except (RuntimeError, ValueError) as error:
                        record["retry_error"] = str(error)
                        print(f"  UNRESOLVED {str(error)[:160]}", flush=True)
                return best, records
        except (RuntimeError, ValueError) as error:
            records.append({"altitude_ft": h, "status": "not_solved", "error": str(error)})
            print(f"  FAILED {str(error)[:180]}", flush=True)
    return None, records


def render_table(output, results, step):
    """Presentation only: reproduce the slide's row order, including its duplicate."""
    lookup = {(r["mach"], r["margin"], r["dash_seconds"]): r for r in results}
    ordered = [CASES[0], CASES[1], CASES[1], *CASES[2:]]
    rows = []
    for mach, margin, seconds in ordered:
        if (mach, margin, seconds) not in lookup:
            continue
        result = lookup[mach, margin, seconds]
        state = result["lowest_sampled_solution"]
        label = f"Mach {mach:.2f}, {margin:.0%}"
        if mach == 1:
            label += "\n(baseline, recalculated)"
        elif seconds != 5:
            label += f", {seconds}s"
        rows.append([label, f"{state['h']:,.0f} ft" if state else "No checked solution",
                     f"{state['W_TO']:.1f} lb" if state else "—"])
    fig, ax = plt.subplots(figsize=(11, 8))
    ax.axis("off")
    table = ax.table(cellText=rows,
                     colLabels=["P650, 5s unless noted", "Lowest sampled dash\naltitude < 55 lb", "Weight"],
                     cellLoc="center", colWidths=[.39, .36, .25], bbox=[0, .12, 1, .86])
    table.auto_set_font_size(False)
    table.set_fontsize(17)
    for (row, col), cell in table.get_celld().items():
        cell.set_edgecolor("#ff6b35")
        cell.set_linewidth(1.2)
        cell.set_facecolor("#c7cbd0" if row == 0 else "#ded9cd")
        if row and col == 0:
            cell.set_text_props(ha="left")
    ax.text(.5, .075, f"{step:,}-ft search grid | q ≤ 800 psf | P650 lapse fit, recovery 0.96 | installation factor 0.97",
            ha="center", transform=ax.transAxes, fontsize=10)
    ax.text(.5, .035, "Catalogue TSFC retained | requested margin enforced at dash and along climb/acceleration",
            ha="center", transform=ax.transAxes, fontsize=10)
    fig.savefig(output / "p650_dash_table.png", dpi=180, bbox_inches="tight", pad_inches=.1)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--step-ft", type=int, default=1000)
    parser.add_argument("--backend", choices=["ipopt", "cvxopt"], default="ipopt")
    parser.add_argument("--mach", type=float, help="run only matching cases")
    args = parser.parse_args()
    if args.step_ft <= 0 or 50000 % args.step_ft:
        parser.error("step-ft must be a positive divisor of 50,000")
    output = HERE / "plots" / "p650" / "dash_table"
    output.mkdir(parents=True, exist_ok=True)
    fit = json.loads((HERE / "plots/p650/lapse_fit.json").read_text())
    before = {p.name: hashlib.sha256(p.read_bytes()).hexdigest() for p in CORE.glob("*.py")}
    # Copy inputs instead of modifying inputs.py or its baseline MissionCase.
    baseline = inputs.mission_case()
    results = []
    with p650_lapse(fit):
        for mach, margin, seconds in CASES:
            if args.mach is not None and abs(mach - args.mach) > 1e-9:
                continue
            # Relax only the optimizer cap, not the table's <55-lb requirement.
            # All unlisted settings, including catalogue TSFC selection, remain
            # inherited from model #3. The margin also applies along the path.
            mission = replace(baseline, engine_model="P650-PRO-S-R", M=mach, accel_margin=margin,
                              t_super=float(seconds), W_max=150.0)
            state, trials = run(mission, args.step_ft, args.backend)
            result = {"mach": mach, "margin": margin, "dash_seconds": seconds,
                      "mission": asdict(mission), "lowest_sampled_solution": state, "trials": trials}
            results.append(result)
            (output / f"M{mach:.2f}_margin{margin:.2f}_{seconds}s.json").write_text(json.dumps(json_safe(result), indent=2, allow_nan=False) + "\n")
    # Record core-source hashes and fit coefficients with the outputs so later
    # integration can reproduce the assumptions and verify source preservation.
    after = {p.name: hashlib.sha256(p.read_bytes()).hexdigest() for p in CORE.glob("*.py")}
    assert before == after, "core source files changed during the study"
    metadata = {"grid_step_ft": args.step_ft, "backend": args.backend, "core_source_sha256": before,
                "lapse_fit": fit, "weight_requirement_lb": 55,
                "fuel_model": "Unchanged catalogue TSFC and original mission fuel equations",
                "margin_definition": "(installed thrust - drag)/drag; explicit dash constraint and path margin",
                "results": results}
    (output / "study.json").write_text(json.dumps(json_safe(metadata), indent=2, allow_nan=False) + "\n")
    with (output / "summary.csv").open("w", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(["mach", "margin", "dash_seconds", "lowest_sampled_altitude_ft", "weight_lb", "drag_lbf", "installed_thrust_lbf", "dash_margin", "q_psf"])
        for r in results:
            s = r["lowest_sampled_solution"]
            writer.writerow([r["mach"], r["margin"], r["dash_seconds"]] +
                            ([s[k] for k in ["h", "W_TO", "D", "installed_thrust_lbf", "dash_thrust_margin", "dash_q_psf"]] if s else [""] * 6))
    render_table(output, results, args.step_ft)
    print(f"SAVED {output}; sizing source hashes unchanged", flush=True)


if __name__ == "__main__":
    main()
