"""Assess measured LogD incremental to mouse-only calibration within each release."""

from pathlib import Path

import numpy as np
import pandas as pd


OUT = Path(__file__).resolve().parent
ROOT = OUT.parent
SOURCES = {
    "ExpansionRx": ("analysis_input.csv", "data/expansion/expansion_data_raw.csv"),
    "ASAP_Bienta": ("asap_input.csv", "data/external/ADMET.csv"),
}
MODEL_COLUMNS = {
    "mouse_only": ["mouse_log"],
    "mouse_and_measured_logd": ["mouse_log", "measured_logd"],
}


def read_pairs(campaign, curated_path, raw_path):
    curated = pd.read_csv(ROOT / curated_path, keep_default_na=False)
    exact = curated.human_relation.eq("eq") & curated.mouse_relation.eq("eq")
    data = curated.loc[exact, [
        "split", "row_id", "contributing_pair_ids", "paired_exact_replicates",
        "scaffold", "human_log", "mouse_log",
    ]].copy()
    data.insert(0, "campaign", campaign)
    for col in ["human_log", "mouse_log"]:
        data[col] = pd.to_numeric(data[col], errors="raise")
        assert np.isfinite(data[col]).all()
    raw = pd.read_csv(ROOT / raw_path, dtype=str, keep_default_na=False)
    logd = raw.set_index("Molecule Name", verify_integrity=True).LogD.str.strip()
    labels = []
    for row in data.itertuples(index=False):
        ids = row.contributing_pair_ids.split("|")
        if len(ids) != row.paired_exact_replicates:
            raise ValueError(f"Mismatch in contributing identifiers for {row.row_id}")
        readings = logd.loc[ids]
        values = pd.to_numeric(readings, errors="coerce")
        finite = np.isfinite(values)
        censored = readings.str.match(r"^[<>]")
        missing = readings.eq("")
        if not (finite | censored | missing).all():
            raise ValueError(f"Unknown LogD reporting convention for {row.row_id}")
        status = "numeric" if finite.any() else ("bound_only" if censored.any() else "missing")
        labels.append((
            "|".join(readings), int(finite.sum()), int(censored.sum()), int(missing.sum()),
            float(values[finite].median()) if finite.any() else np.nan, status,
        ))
    columns = [
        "source_logd_readings", "n_numeric_readings", "n_bound_readings",
        "n_blank_readings", "measured_logd", "logd_status",
    ]
    return data.join(pd.DataFrame(labels, index=data.index, columns=columns))


def design(rows, columns):
    return np.column_stack((np.ones(len(rows)), rows[columns].to_numpy()))


def scaffold_interval(scaffolds, difference, seed):
    groups, inverse = np.unique(scaffolds, return_inverse=True)
    sizes = np.bincount(inverse)
    summed = np.bincount(inverse, weights=difference)
    draws = np.random.default_rng(seed).multinomial(
        len(groups), np.full(len(groups), 1 / len(groups)), size=5000
    )
    return np.quantile((draws @ summed) / (draws @ sizes), [0.025, 0.975])


def main():
    availability, coefficients, evaluation, ledgers = [], [], [], []
    for i, (campaign, paths) in enumerate(SOURCES.items()):
        data = read_pairs(campaign, *paths)
        complete = data.logd_status.eq("numeric")
        for split, part in data.groupby("split"):
            availability.append(dict(
                campaign=campaign, split=split, exact_clearance_pairs=len(part),
                numeric_logd=int(part.logd_status.eq("numeric").sum()),
                bound_only_logd=int(part.logd_status.eq("bound_only").sum()),
                missing_logd=int(part.logd_status.eq("missing").sum()),
                multiple_numeric_logd=int(part.n_numeric_readings.gt(1).sum()),
                numeric_and_bound=int((part.n_numeric_readings.gt(0) & part.n_bound_readings.gt(0)).sum()),
                numeric_and_blank=int((part.n_numeric_readings.gt(0) & part.n_blank_readings.gt(0)).sum()),
            ))
        train = data.loc[complete & data.split.eq("train")]
        test = data.loc[complete & data.split.eq("test")]
        absolute_errors = {}
        for name, columns in MODEL_COLUMNS.items():
            matrix = design(train, columns)
            coef, _, rank, _ = np.linalg.lstsq(matrix, train.human_log, rcond=None)
            if rank != matrix.shape[1]:
                raise ValueError(f"Rank-deficient model for {campaign}, {name}")
            pred = design(test, columns) @ coef
            data.loc[test.index, f"test_prediction_{name}"] = pred
            absolute_errors[name] = np.abs(pred - test.human_log.to_numpy())
            coefficients.append(dict(
                campaign=campaign, model=name, n_train=len(train), intercept=coef[0],
                mouse_log_slope=coef[1],
                measured_logd_slope=coef[2] if "measured_logd" in columns else np.nan,
            ))
        base, extra = absolute_errors.values()
        delta = extra - base
        low, high = scaffold_interval(test.scaffold, delta, seed=20261210 + i)
        evaluation.append(dict(
            campaign=campaign, n_train=len(train), n_test=len(test),
            test_scaffolds=test.scaffold.nunique(),
            mae_mouse_only=base.mean(), mae_mouse_and_measured_logd=extra.mean(),
            delta_mae_augmented_minus_base=delta.mean(), delta_ci025=low, delta_ci975=high,
            test_below_train_logd_min=int((test.measured_logd < train.measured_logd.min()).sum()),
            test_above_train_logd_max=int((test.measured_logd > train.measured_logd.max()).sum()),
        ))
        ledgers.append(data)
    pd.DataFrame(availability).to_csv(OUT / "measured_logd_availability.csv", index=False)
    pd.DataFrame(coefficients).to_csv(OUT / "measured_logd_models.csv", index=False)
    pd.DataFrame(evaluation).to_csv(OUT / "measured_logd_results.csv", index=False)
    pd.concat(ledgers, ignore_index=True).to_csv(OUT / "measured_logd_rows.csv", index=False)
    print(pd.DataFrame(evaluation).to_string(index=False))
    print(pd.DataFrame(availability).to_string(index=False))


if __name__ == "__main__":
    main()
