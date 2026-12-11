"""Recompute the S9 direct-vs-structure graph contrast from the paired predictions."""
from pathlib import Path
import numpy as np
import pandas as pd


HERE = Path(__file__).resolve().parent
PROJECT = HERE.parents[1]
SOURCE = PROJECT / "phase3_missingness"
MODELS = ["gnn_mouse_direct", "gnn_structure"]
N_REPEATS = 5000


def check_availability():
    archived = pd.read_csv(SOURCE / "observed_availability.csv").query("roster=='curated_test'")
    rows = []
    for campaign, fname in [("expansion", "analysis_input.csv"), ("asap", "asap_input.csv")]:
        native = pd.read_csv(PROJECT / fname).query("split=='test' and mouse_relation=='eq'").copy()
        native["quartile"] = (4 * (native.mouse_log.rank() - .5) / len(native)).astype(int) + 1
        for quartile, group in native.groupby("quartile"):
            label = f"Q{quartile}"
            row = archived.query("campaign==@campaign and quartile==@label").iloc[0]
            exact = group.human_relation.eq("eq").sum()
            assert exact == row.human_exact_n and len(group) == row.n
            rows.append(dict(campaign=campaign, quartile=label, exact=int(exact), total=len(group)))
    return pd.DataFrame(rows)


def replay(campaign, index, frame, archived):
    n = len(frame)
    assert frame.row_id.is_monotonic_increasing
    obs = frame.human_log.to_numpy()
    direct, structure = frame[MODELS].to_numpy().T
    delta = np.abs(direct - obs) - np.abs(structure - obs)
    gap = np.abs(direct - structure)
    race = -np.log(np.random.default_rng(np.random.SeedSequence([20261208, index])).random((n, N_REPEATS)).T)
    rows = []
    for scenario, rates in archived.groupby(["mechanism", "driver", "direction", "strength"]):
        mechanism, driver, direction, strength = scenario
        weights = np.ones(n)
        if mechanism != "MCAR":
            rank = (frame[driver].rank().to_numpy() - 1) / (n - 1)
            weights = strength ** (rank if direction == "high" else 1 - rank)
        order = np.argsort(race / weights, axis=1, kind="stable")
        for item in rates.itertuples():
            hidden = order[:, :item.n_hidden]
            hidden_gap = gap[hidden].sum(axis=1)
            observed_delta_sum = delta.sum() - delta[hidden].sum(axis=1)
            visible = observed_delta_sum / item.n_observed
            upper = (observed_delta_sum + hidden_gap) / n
            lower = (observed_delta_sum - hidden_gap) / n
            assert delta.mean() < 0 and (lower <= delta.mean() + 1e-12).all()
            assert (upper >= delta.mean() - 1e-12).all()
            identified = int((upper < 0).sum())
            reversals = int((visible > 0).sum())
            assert (identified, reversals) == (item.sign_identified_count, item.reversal_count)
            assert abs(visible.mean() - item.mean_observed_delta) < 1e-12
            rows.append(dict(campaign=campaign, mechanism=mechanism, driver=driver, direction=direction,
                             strength=strength, masked_fraction=item.missing_rate, total=n, visible=item.n_observed,
                             complete_delta=delta.mean(), mean_visible_delta=visible.mean(),
                             identified=identified, reversals=reversals, draws=N_REPEATS))
    return rows


if __name__ == "__main__":
    check_availability().to_csv(HERE / "s9_availability.csv", index=False)
    panels = pd.read_csv(SOURCE / "complete_panel.csv", dtype={"row_id": str})
    contrasts = pd.read_csv(SOURCE / "contrast_sensitivity.csv")
    selected = contrasts.query("model=='gnn_mouse_direct' and reference=='gnn_structure'").copy()
    rows = []
    for index, campaign in enumerate(["expansion", "asap"]):
        panel = panels.query("campaign==@campaign")
        rows.extend(replay(campaign, index, panel, selected.query("campaign==@campaign")))
    assert len(rows) == 130
    pd.DataFrame(rows).to_csv(HERE / "s9_replay.csv", index=False)
