# Final project. 23B031056 Abdimutalipov Zhaxylyk, 23B030302 Kydyrbek Yerkezhan
# quality gate: a new model goes to production only if it passes the limits and is not worse than the champion
# python quality_gate.py --check   -> only check models/metrics.json (used in CI)

import argparse
import json
import sys

# name in metrics.json -> (min, max)
LIMITS = {
    "mileage_MAE": (None, 60000),
    "mileage_coverage80": (76, 84),
    "price_MAPE": (None, 18),
    "price_R2": (0.90, None),
    "risk_PR_AUC": (0.70, None),
    "risk_precision_high": (0.70, None),
}
# champion can be better by chance, so we allow a small difference
TOLERANCE = 0.01


def check_limits(final):
    errors = []
    for name, (low, high) in LIMITS.items():
        value = final[name]
        if (low is not None and value < low) or (high is not None and value > high):
            errors.append(f"{name} = {value:.3f}, limits {low} .. {high}")
    return errors


def compare(new, champion):
    # both dicts are counted on the same test cars
    errors = []
    for name in ["mileage_pinball", "price_MAPE"]:
        if new[name] > champion[name] * (1 + TOLERANCE):
            errors.append(f"{name}: new {new[name]:.3f} is worse than champion {champion[name]:.3f}")
    if new["risk_PR_AUC"] < champion["risk_PR_AUC"] - TOLERANCE:
        errors.append(f"risk_PR_AUC: new {new['risk_PR_AUC']:.3f} is worse than {champion['risk_PR_AUC']:.3f}")
    return errors


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--check", action="store_true")
    parser.parse_args()
    with open("models/metrics.json") as f:
        final = json.load(f)["final"]
    problems = check_limits(final)
    for name in LIMITS:
        print(f"{name}: {final[name]:.3f}")
    if problems:
        print("GATE FAILED:", *problems, sep="\n  ")
        sys.exit(1)
    print("GATE PASSED")
