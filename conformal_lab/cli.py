import argparse
import json

import numpy as np
from sklearn.ensemble import RandomForestRegressor
from sklearn.model_selection import train_test_split

from .conformal import calibrate, intervals, metrics


def run(seed=42, alpha=0.1, n=1200, min_group_size=30):
    if n < 60:
        raise ValueError("n must be at least 60")
    rng = np.random.default_rng(seed)
    x = rng.normal(size=(n, 4))
    groups = np.where(x[:, 0] >= 0, "high_noise", "low_noise")
    noise = np.where(groups == "high_noise", 2.5, 0.5)
    y = 3 * x[:, 0] + 1.5 * x[:, 1] + np.sin(x[:, 2]) + rng.normal(size=n) * noise
    indices = np.arange(n)
    train, rest = train_test_split(indices, test_size=0.4, random_state=seed, stratify=groups)
    calibration, test = train_test_split(rest, test_size=0.5, random_state=seed, stratify=groups[rest])
    model = RandomForestRegressor(n_estimators=80, max_depth=8, random_state=seed, n_jobs=1)
    model.fit(x[train], y[train])
    cal = calibrate(y[calibration], model.predict(x[calibration]), groups[calibration], alpha, min_group_size)
    predictions = model.predict(x[test])
    reports = {}
    for mode in ("pooled", "cohort"):
        lo, hi, fallback = intervals(predictions, groups[test], cal, mode)
        reports[mode] = metrics(y[test], lo, hi, groups[test], fallback)
    return {"seed": seed, "alpha": alpha, "target_coverage": 1-alpha,
            "split_sizes": {"train": len(train), "calibration": len(calibration), "test": len(test)},
            "calibration_cohort_sizes": cal.cohort_sizes, "min_group_size": min_group_size,
            "evaluation": reports}


def main():
    parser = argparse.ArgumentParser(description="Compare pooled vs cohort split-conformal intervals")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--alpha", type=float, default=0.1)
    parser.add_argument("--n", type=int, default=1200)
    parser.add_argument("--min-group-size", type=int, default=30)
    args = parser.parse_args()
    print(json.dumps(run(args.seed, args.alpha, args.n, args.min_group_size), indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
