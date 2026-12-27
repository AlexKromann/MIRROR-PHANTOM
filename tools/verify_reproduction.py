"""Check frozen simulated evidence and freshly generated standalone results."""
import argparse
import json
from pathlib import Path
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
METHODS = dict(gmo10="gmo10_fixed_dev", gmo15="gmo15_fixed_dev",
               box200="box200_fixed_dev", torque_gmo10="torque_gmo10_fixed_dev",
               shared="shared_budget", public="common_observable_budget",
               robust_or="common_fixed_or_robust", aci="gmo10_aci_observed_matched")

def read(path):
    return json.loads(path.read_text(encoding="utf-8-sig"))

def verify(full):
    results = ROOT / "results"
    fixtures = ROOT / "fixtures"
    output = {}
    for phase in ("5G", "5H"):
        actual = read(results / f"Phase-{phase}/mathematical-verification.json")
        expected = read(fixtures / f"expected-{phase.lower()}-math.json")
        assert actual == expected, f"Phase {phase} deterministic mathematical evidence differs"
        output[f"phase_{phase}_math_exact"] = True
    assert read(results / "verification/synthetic-interface.json") == read(fixtures / "expected-synthetic-interface.json")
    output["synthetic_interface_exact"] = True
    output["browser_numerics"] = read(results / "verification/browser-numerics.json")
    assert output["browser_numerics"]["pass"]
    bank = read(fixtures / "replay-data.json")
    assert bank["adaptation"] == "HOLD"
    aggregates = {key: [0, 0] for key in METHODS}
    points = eligible = 0
    suits = ("persistent", "weak", "combined", "common_combined", "preload", "rotating")
    for case in bank["cases"]:
        active = np.max(np.abs(case["truth"]["external"]), axis=1) > .02
        tail = active & (np.asarray(case["t"]) >= 1.8) & (case["condition"] in suits)
        points += len(active)
        eligible += sum(case["truth"]["eligible"])
        assert case["shadow"]["adaptation"] == "HOLD"
        for name in METHODS:
            aggregates[name][0] += int(np.sum(tail & case["alarms"][name]))
            aggregates[name][1] += int(tail.sum())
        assert case["alarms"]["public"] == case["alarms"]["gmo10"]
    assert points == 11060 and eligible == 1134
    assert aggregates == bank["aggregate"]["sustained"]
    output.update(cases=len(bank["cases"]), points=points, eligible=eligible, sustained=aggregates)
    if full:
        historical = results / "Phase-5H"
        plants = read(historical / "plant-bank.json")
        assert len(plants) == 22 and all(x["verification"]["pass_gate"] for x in plants)
        evaluations = read(historical / "benchmark.json")
        assert len(evaluations) == 20 and all(x["qualified"] for x in evaluations)
        maximum = {}
        for case in bank["cases"]:
            folder = historical / "benchmark" / case["id"]
            regenerated = read(folder / "series.json")
            for new, old in (("seq", case["sequence"]), ("eligible", case["truth"]["eligible"])):
                assert regenerated[new] == old, (case["id"], new)
            for name, method in METHODS.items():
                assert regenerated["alarms"][method] == case["alarms"][name], (case["id"], name)
            for key, old in (("t", case["t"]), ("processing", case["processing"]),
                             ("q", case["truth"]["pose"]), ("external", case["truth"]["external"]),
                             ("force", case["truth"]["force"]), ("residual", case["residuals"]["gmo10"])):
                difference = float(np.max(np.abs(np.asarray(regenerated[key])-old)))
                maximum[key] = max(maximum.get(key, 0.), difference)
                assert difference <= 1e-9, (case["id"], key, difference)
        stream = read(results / "Phase-6A/stream-qualification.json")
        assert stream["all_observer_comparison_pass"] and stream["common_points"] == points
        assert stream["adaptation"] == "HOLD"
        output.update(full_plant_cases=len(plants), full_benchmark_cases=len(evaluations),
                      full_regenerated_max_abs_differences=maximum, stream_comparison_pass=True,
                      stream_max_observer_error_Nm=stream["max_observer_error_Nm"],
                      stream_compute=stream["archive_compute"], stream_stress=stream["stress"]["compute"])
    output["pass"] = True
    path = results / "verification/reproduction.json"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(output, indent=2), encoding="utf-8")
    print(json.dumps(output, indent=2))

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--full", action="store_true")
    verify(parser.parse_args().full)
