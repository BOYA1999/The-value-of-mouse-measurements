"""Compare mouse-information controls on the exact reference selections used in bridge_replay.py."""
import json
from pathlib import Path

import numpy as np
import pandas as pd


HERE = Path(__file__).resolve().parent
METHODS = ("human_reference_median", "mouse_slope_one", "mouse_frozen_slope_plus_offset", "frozen_mouse_affine")


def controls(panel, selections):
    panel = panel.reset_index(drop=True)
    index = pd.Index(panel.compound)
    assert index.is_unique
    human = np.log10(panel.HLM_uL_min_mg.to_numpy())
    mouse = np.log10(panel.MLM_uL_min_mg.to_numpy())
    base = panel.base_pred_log10.to_numpy()
    parents = panel.neutral_parent_connectivity.to_numpy()
    mass = np.zeros(len(panel))
    errors = np.zeros((len(panel), len(METHODS)))
    hits = np.zeros_like(errors)
    for choice in selections.itertuples(index=False):
        anchors = index.get_indexer(json.loads(choice.reference_ids))
        assert len(anchors) == 3 and np.all(anchors >= 0)
        chosen_parents = set(parents[anchors])
        assert len(chosen_parents) == 3 and chosen_parents == set(json.loads(choice.reference_connectivity))
        keep = ~np.isin(parents, list(chosen_parents))
        assert keep.sum() == choice.n_test and not keep[anchors].any()
        predictions = np.column_stack((
            np.full(keep.sum(), np.median(human[anchors])),
            mouse[keep] + np.median(human[anchors] - mouse[anchors]),
            base[keep] + np.median(human[anchors] - base[anchors]),
            base[keep],
        ))
        loss = np.abs(predictions - human[keep, None])
        assert np.isclose(loss[:, 2].mean(), choice.adjusted_mae)
        errors[keep] += choice.probability * loss
        hits[keep] += choice.probability * (loss <= np.log10(2))
        mass[keep] += choice.probability
    assert np.allclose(mass, panel.full_sampling_probability_of_evaluation)
    target_errors = errors / mass[:, None]
    target_hits = hits / mass[:, None]
    assert np.allclose(target_errors[:, 2], panel.expected_adjusted_abs_error)
    assert np.allclose(target_hits[:, 2], panel.expected_adjusted_twofold)
    assert np.allclose(target_errors[:, 3], panel.original_abs_error)
    assert np.allclose(target_hits[:, 3], panel.original_twofold)
    return target_errors, target_hits


def summarize(source, errors, hits):
    return [
        dict(source_id=source, n_targets=len(errors), method=method,
             mae_log10=errors[:, j].mean(), twofold_expected_rate=hits[:, j].mean(),
             twofold_expected_count=hits[:, j].sum(),
             delta_mae_vs_human_reference_median=(errors[:, j] - errors[:, 0]).mean())
        for j, method in enumerate(METHODS)
    ]


def main():
    panels = pd.read_csv(HERE / "bridge_targets.csv", dtype={"compound": str})
    selections = pd.read_csv(HERE / "bridge_reference_sets.csv")
    rows, all_errors, all_hits = [], [], []
    for source, panel in panels.groupby("source_id"):
        errors, hits = controls(panel, selections.loc[selections.source_id.eq(source)])
        rows.extend(summarize(source, errors, hits))
        all_errors.append(errors)
        all_hits.append(hits)
    rows.extend(summarize("ALL_DIRECT", np.vstack(all_errors), np.vstack(all_hits)))
    result = pd.DataFrame(rows)
    result.to_csv(HERE / "bridge_controls.csv", index=False, encoding="utf-8-sig")
    print(result.round(4).to_string(index=False))


if __name__ == "__main__":
    main()
