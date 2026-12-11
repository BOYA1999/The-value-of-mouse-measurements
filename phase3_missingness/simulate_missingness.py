"""Replay selective human-assay availability using archived paired predictions."""
from decimal import Decimal, ROUND_HALF_UP
import hashlib
import json
from pathlib import Path
import platform

import numpy as np
import pandas as pd
import threadpoolctl


HERE = Path(__file__).resolve().parent
PROJECT = HERE.parent
SEED = 20261208
REPLICATES = 5000
RATES = (0.10, 0.20, 0.40, 0.60, 0.80)
CAMPAIGNS = ("expansion", "asap")
DRIVERS = ("mouse_log", "max_train_tanimoto", "human_log")
PAIRS = (
    ("gnn_mouse_direct", "gnn_structure"),
    ("rf_mouse", "rf_structure"),
    ("foundation_mouse", "foundation_structure"),
    ("gnn_mouse_direct", "mouse_linear"),
    ("gnn_mouse_residual", "mouse_linear"),
    ("rf_mouse", "mouse_linear"),
    ("foundation_mouse", "mouse_linear"),
    ("gnn_mouse_direct", "rf_mouse"),
)
MODELS = list(dict.fromkeys(m for pair in PAIRS for m in pair))


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def read_panel(campaign):
    source = PROJECT / ("analysis_input.csv" if campaign == "expansion" else "asap_input.csv")
    core_file = PROJECT / "evaluation" / campaign / "compound_results.csv"
    seed_file = PROJECT / "models" / campaign / "predictions.csv"
    foundation_file = PROJECT / "foundation" / "predictions.csv"
    def load(path):
        return pd.read_csv(path, dtype={"row_id": str})
    native = load(source)
    exact = native[native.split.eq("test") & native.human_relation.eq("eq")
                   & native.mouse_relation.eq("eq") & np.isfinite(native.human_log)
                   & np.isfinite(native.mouse_log)].set_index("row_id", verify_integrity=True)
    panel = load(core_file).set_index("row_id", verify_integrity=True).sort_index()
    foundation = load(foundation_file).query("dataset == @campaign").set_index("row_id", verify_integrity=True)
    assert panel.index.equals(exact.index.sort_values()) and panel.index.equals(foundation.index.sort_values())
    assert panel.dataset.eq(campaign).all() and panel.split.eq("test").all()
    assert len(panel) == {"expansion": 515, "asap": 95}[campaign]
    for frame in (exact, foundation):
        linked = frame.loc[panel.index]
        assert linked.structure_key.equals(panel.structure_key)
        np.testing.assert_allclose(linked[["human_log", "mouse_log"]], panel[["human_log", "mouse_log"]], rtol=0, atol=1e-11)
    panel = panel.join(foundation[["foundation_structure", "foundation_mouse"]])
    # Replay the existing seed ensemble before any simulated masking.
    old = load(seed_file)
    core_models = [m for m in MODELS if not m.startswith("foundation_")]
    seeds = old[old.row_id.isin(panel.index) & old.model.isin(core_models)]
    assert not seeds.duplicated(["row_id", "model", "seed"]).any()
    for model, frame in seeds.groupby("model"):
        assert set(frame.seed) == ({-1} if model == "mouse_linear" else {17, 41, 79})
        assert frame.groupby("row_id").size().eq(frame.seed.nunique()).all()
    replay = seeds.pivot_table(index="row_id", columns="model", values="prediction", aggfunc="mean")
    np.testing.assert_allclose(replay.loc[panel.index, core_models], panel[core_models], rtol=0, atol=2e-7)
    assert np.isfinite(panel[MODELS + list(DRIVERS)]).all().all()
    assert panel.max_train_tanimoto.between(0, 1).all()
    panel = panel[["structure_key", "scaffold", *DRIVERS, *MODELS]].copy()
    panel.insert(0, "campaign", campaign)
    paths = (source, core_file, seed_file, foundation_file)
    return panel.reset_index(), {str(p.relative_to(PROJECT)): sha(p) for p in paths}


def scenarios(ranks):
    yield "MCAR", "none", "random", 1, np.ones(len(ranks))
    for driver in DRIVERS:
        mechanism = "MNAR" if driver == "human_log" else "MAR"
        for direction in ("high", "low"):
            t = ranks[driver].to_numpy()
            if direction == "low":
                t = 1 - t
            for strength in (4, 16):
                yield mechanism, driver, direction, strength, strength**t


def replay(panel, index):
    n = len(panel)
    ranks = (panel[list(DRIVERS)].rank(method="average") - 1) / (n - 1)
    predictions = panel[MODELS].to_numpy()
    ae = np.abs(predictions - panel.human_log.to_numpy()[:, None])
    a = [MODELS.index(model) for model, ref in PAIRS]
    b = [MODELS.index(ref) for model, ref in PAIRS]
    diffs = ae[:, a] - ae[:, b]
    gaps = np.abs(predictions[:, a] - predictions[:, b])
    assert (np.abs(diffs) <= gaps + 1e-12).all()
    full_delta = diffs.mean(axis=0)
    full_mae = ae.mean(axis=0)
    assert not np.any(full_delta == 0), "Reference direction ties need a separate convention."
    rng = np.random.default_rng(np.random.SeedSequence([SEED, index]))
    u = rng.random((n, REPLICATES))
    u[u == 0] = np.nextafter(0., 1.)
    races = np.ascontiguousarray(-np.log(u.T))
    stats_matrix = np.column_stack((ae, diffs, gaps, ranks.to_numpy()))
    blocks = np.cumsum([len(MODELS), len(PAIRS), len(PAIRS)])
    totals = stats_matrix.sum(axis=0)
    model_rows, contrast_rows, diagnostic_rows = [], [], []
    replicate_ids = np.arange(REPLICATES)[:, None]
    for mech, driver, direction, strength, weights in scenarios(ranks):
        order = np.argsort(races / weights, axis=1, kind="stable")
        priority = np.empty_like(order)
        priority[replicate_ids, order] = np.arange(n)
        for rate in RATES:
            k = int((Decimal(str(rate)) * n).to_integral_value(rounding=ROUND_HALF_UP))
            kept = n - k
            group = dict(campaign=CAMPAIGNS[index], mechanism=mech, driver=driver, direction=direction,
                         strength=strength, missing_rate=rate, n_total=n, n_hidden=k, n_observed=kept,
                         n_replicates=REPLICATES)
            observed = priority >= k
            assert np.all(observed.sum(axis=1) == kept)
            sums = observed.astype(float) @ stats_matrix
            error_sum, diff_sum, gap_sum, rank_sum = np.split(sums, blocks, axis=1)
            obs_mae, obs_delta = error_sum / kept, diff_sum / kept
            hidden_gap = totals[blocks[1]:blocks[2]] - gap_sum
            lower = (diff_sum - hidden_gap) / n
            upper = (diff_sum + hidden_gap) / n
            assert (lower <= full_delta + 1e-12).all() and (upper >= full_delta - 1e-12).all()
            np.testing.assert_allclose(obs_mae[:, a] - obs_mae[:, b], obs_delta, rtol=0, atol=2e-12)
            identified = np.where(full_delta < 0, upper < 0, lower > 0)
            reversal = obs_delta * full_delta < 0
            q_delta = np.quantile(obs_delta, (0.025, 0.975), axis=0)
            q_mae = np.quantile(obs_mae, (0.025, 0.975), axis=0)
            for j, (name, ref) in enumerate(PAIRS):
                estimate = float(obs_delta[:, j].mean())
                p = float(reversal[:, j].mean())
                contrast_rows.append(dict(**group, model=name, reference=ref, full_delta=full_delta[j],
                    mean_observed_delta=estimate, bias=estimate-full_delta[j],
                    observed_delta_q025=q_delta[0,j], observed_delta_q975=q_delta[1,j],
                    observed_delta_sd=obs_delta[:,j].std(ddof=1), reversal_count=int(reversal[:,j].sum()),
                    reversal_rate=p, reversal_mcse=np.sqrt(p*(1-p)/REPLICATES), tie_count=int((obs_delta[:,j]==0).sum()),
                    bound_lower_mean=lower[:,j].mean(), bound_upper_mean=upper[:,j].mean(),
                    bound_width_mean=(upper[:,j]-lower[:,j]).mean(), sign_identified_count=int(identified[:,j].sum()),
                    sign_identified_rate=identified[:,j].mean()))
            for j, name in enumerate(MODELS):
                estimate = float(obs_mae[:,j].mean())
                model_rows.append(dict(**group, model=name, full_mae=full_mae[j], mean_observed_mae=estimate,
                    bias=estimate-full_mae[j], observed_mae_q025=q_mae[0,j], observed_mae_q975=q_mae[1,j],
                    observed_mae_sd=obs_mae[:,j].std(ddof=1)))
            diag = dict(**group, realized_missing_fraction=k/n, min_weight=weights.min(), max_weight=weights.max())
            mask_id = "|".join(panel.loc[~observed[0], "row_id"])
            diag["replicate0_hidden_ids_sha256"] = hashlib.sha256(mask_id.encode("utf-8")).hexdigest()
            for j, d in enumerate(DRIVERS):
                diag[f"hidden_{d}_rank"] = ((totals[blocks[2]+j]-rank_sum[:,j])/k).mean()
                diag[f"observed_{d}_rank"] = (rank_sum[:,j]/kept).mean()
            diagnostic_rows.append(diag)
    return contrast_rows, model_rows, diagnostic_rows


def main():
    all_contrasts, all_models, all_diag, panels, hashes = [], [], [], [], {}
    with threadpoolctl.threadpool_limits(limits=2):
        for i, campaign in enumerate(CAMPAIGNS):
            panel, source_hashes = read_panel(campaign)
            c, m, d = replay(panel, i)
            all_contrasts.extend(c)
            all_models.extend(m)
            all_diag.extend(d)
            panels.append(panel)
            hashes.update(source_hashes)
    outputs = {"complete_panel.csv":pd.concat(panels,ignore_index=True),
               "contrast_sensitivity.csv":pd.DataFrame(all_contrasts),
               "model_mae.csv":pd.DataFrame(all_models), "mechanism_diagnostics.csv":pd.DataFrame(all_diag)}
    for name, frame in outputs.items():
        frame.to_csv(HERE/name, index=False)
    metadata = dict(numpy=np.__version__, pandas=pd.__version__, threadpoolctl=threadpoolctl.__version__,
        python=platform.python_version(), replicates=REPLICATES, seed=SEED, input_sha256=hashes,
        generator="PCG64, default_rng(SeedSequence([20261208, campaign_index]))",
        mask_rule="U=random((N,5000)); hide k smallest -log(U)/w in each column; rows sorted by string row_id",
        quantiles="linear empirical 0.025 and 0.975 over repeated masks", interval_meaning="simulation spread",
        units={"expansion":"log10 of mL/min/kg", "asap":"log10 of uL/min/mg microsomal protein"},
        missing_label="human only", complete_zero_effects="none", modeling="fixed archived predictions",
        effect="MAE(model)-MAE(reference)", script_sha256=sha(Path(__file__)),
        output_sha256={name:sha(HERE/name) for name in outputs})
    plans = {p.name: sha(p) for p in HERE.glob("*plan*.md")}
    metadata["plan_sha256"] = plans
    (HERE/"simulation_manifest.json").write_text(json.dumps(metadata,indent=2)+"\n",encoding="utf-8")
    print({name:len(frame) for name,frame in outputs.items()})


if __name__ == "__main__":
    main()
