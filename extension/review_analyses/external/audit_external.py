"""Recompute literature-series errors, catalogue checks, identity counts and threshold records."""
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
EXT = ROOT / "extension"
MODELS = ["gnn_structure", "gnn_mouse_direct", "gnn_mouse_residual", "mouse_linear"]


def series_metrics():
    summaries = []
    matched = pd.read_csv(EXT / "external" / "verified_input.csv")
    panels = [
        ("koovits", ROOT / "evaluation/primary_audit", "strict"),
        ("wuitschik", EXT / "external", "strict"),
        ("blaser", EXT / "external", "connectivity sensitivity"),
        ("kumar", EXT / "kumar", "neutral-parent sensitivity"),
    ]
    for fit in ("expansion", "asap"):
        for series, folder, role in panels:
            scores = pd.read_csv(folder / f"{fit}_predictions.csv")
            scores = scores[scores.dataset.eq(series) & scores.model.isin(MODELS)]
            if folder == EXT / "external":
                # Keep the prespecified parent representation. Enumerations have distinct IDs and keys.
                keys = matched.loc[matched.dataset.eq(series), ["row_id", "structure_key"]]
                scores = scores.merge(keys, on=["row_id", "structure_key"], validate="many_to_one")
            wide = scores.pivot(index=["row_id", "human_log"], columns="model", values="prediction")
            assert not wide[MODELS].isna().any().any() and wide.index.get_level_values("row_id").is_unique
            errors = wide.sub(wide.index.get_level_values("human_log").to_numpy(), axis=0).abs()
            mae = errors.mean()
            delta = errors.subtract(errors["gnn_structure"], axis=0).mean()
            stored = pd.read_csv(folder / ("metrics.csv" if series == "kumar" else "external_metrics.csv"))
            if "dataset" in stored:
                stored = stored[stored.dataset.eq(series)]
            stored = stored[stored.source.eq(fit)].set_index("model")
            np.testing.assert_allclose(mae[MODELS], stored.loc[MODELS, "mae"], rtol=1e-8)
            summaries.append(dict(series=series, role=role, source=fit, n=len(wide), **mae[MODELS].to_dict(),
                                  delta_direct=delta.gnn_mouse_direct, delta_species_difference=delta.gnn_mouse_residual))
    blaser = pd.read_csv(EXT / "external/all_positive_mouse_predictions.csv")
    blaser = blaser[blaser.dataset.eq("blaser") & blaser.model.eq("mouse_linear")]
    kumar = pd.read_csv(EXT / "kumar_fallback/crosscheck_predictions.csv")
    kumar = kumar[kumar.model.eq("mouse_linear")].assign(
        human_log=lambda x: np.log10(x.human_uL_min_mg), prediction=lambda x: x.prediction_log10)
    for series, raw, key in (("blaser", blaser, "paper_compound"), ("kumar", kumar, "paper_id")):
        for fit, rows in raw.groupby("source", sort=False):
            assert rows[key].is_unique
            summaries.append(dict(series=series, role="all quantitative pairs", source=fit, n=len(rows),
                                  mouse_linear=(rows.prediction - rows.human_log).abs().mean()))
    summary = pd.DataFrame(summaries)
    summary.to_csv(HERE / "external_paired_mae.csv", index=False, float_format="%.9f")
    table_text = (EXT / "paper/external_series.md").read_text(encoding="utf-8-sig")
    table_rows = [line for line in table_text.splitlines() if line.startswith("| ")]
    assert len(table_rows) == 8
    for line in table_rows[2:]:
        label, n, *cells = [x.strip() for x in line.strip("|").split("|")]
        series = label.split(",")[0].lower()
        rows = summary[summary.series.eq(series) & summary.n.eq(int(n))].set_index("source")
        assert len(rows) == 2
        for column, cell in zip(("delta_direct", "delta_species_difference", "mouse_linear"), cells, strict=True):
            values = rows.loc[["expansion", "asap"], column]
            if values.isna().all():
                assert cell == "—"
            else:
                assert [round(v, 3) for v in values] == [float(v.replace("−", "-")) for v in cell.split("/")]


def catalogue():
    cat = ROOT / "data/external/chembl"
    raw = pd.read_parquet(cat / "ChEMBL_MLM_CL_unscaled_raw.parquet")
    h = pd.read_parquet(cat / "ChEMBL_HLM_CL_unscaled_aggregated.parquet")
    w = pd.read_csv(EXT / "qc/wuitschik_independent_crosswalk.csv")
    mouse = raw[raw.doc_doi.eq("10.1021/jm9018788")]
    assert mouse.assay_id.unique().tolist() == [633679] and len(mouse) == 39
    assert mouse.standard_relation.eq("=").all() and mouse.standard_units.eq("mL.min-1.g-1").all()
    w = w.loc[w.mouse_printed.notna(), ["structure_key", "mouse_printed", "human_printed"]]
    paired = w.merge(mouse[["standard_inchi_key", "standard_value"]], left_on="structure_key",
                     right_on="standard_inchi_key", validate="one_to_one").merge(
        h[["OPENADMET_INCHIKEY", "standard_value_median", "assay_id_count"]], left_on="structure_key",
        right_on="OPENADMET_INCHIKEY", validate="one_to_one")
    assert len(paired) == len(w) == 25 and paired.assay_id_count.eq(1).all()
    assert (paired.mouse_printed * 1000 == paired.standard_value).all()
    assert (paired.human_printed * 1000 == paired.standard_value_median).all()
    assert paired.human_printed.gt(0).sum() == 21 and paired.human_printed.eq(0).sum() == 4
    other = raw[raw.standard_units.eq(mouse.standard_units.iat[0]) & raw.assay_id.ne(633679)]
    groups = [(mouse, "633679"), (other, "other assays using same unit")]
    pd.DataFrame([dict(group=label, records=len(d), median=d.standard_value.median(), units="mL.min-1.g-1")
                  for d, label in groups]).to_csv(HERE / "mouse_catalogue_distribution.csv", index=False)


def identity_counts():
    keys = {}
    counts = []
    for name, filename in (("expansion", "analysis_input.csv"), ("asap", "asap_input.csv")):
        raw = pd.read_csv(ROOT / f"{name}_audit.csv", usecols=["split", "connectivity", "action"])
        raw_test = raw[raw.split.eq("test")]
        train = set(raw.loc[raw.split.eq("train"), "connectivity"])
        test = set(raw_test.connectivity)
        shared = train & test
        excluded = raw_test.connectivity.isin(shared)
        assert excluded.equals(raw_test.action.eq("excluded_training_connectivity"))
        counts.append(dict(left=f"{name} train", right=f"{name} test", left_unique_keys=len(train),
                           right_unique_keys=len(test), shared_keys=len(shared), excluded_test_records=excluded.sum()))
        keys[name] = set(pd.read_csv(ROOT / filename, usecols=["connectivity"]).connectivity)
    shared = keys["expansion"] & keys["asap"]
    assert set(pd.read_csv(ROOT / "cross_campaign_identity.csv").shared_connectivity) == shared
    counts.append(dict(left="expansion all curated", right="asap all curated", left_unique_keys=len(keys["expansion"]),
                       right_unique_keys=len(keys["asap"]), shared_keys=len(shared)))
    pd.DataFrame(counts).to_csv(HERE / "connectivity_counts.csv", index=False, float_format="%.0f")


def polaris_bound():
    raw = pd.read_csv(ROOT / "data/external/ADMET.csv")
    audit = pd.read_csv(ROOT / "asap_audit.csv").set_index("row_id")
    output = []
    documented = {"HLM": [519, 524, 547, 553], "MLM": [515, 518, 521, 524, 525]}
    for endpoint, indices in documented.items():
        prefix = "human" if endpoint == "HLM" else "mouse"
        flagged = raw[raw.Set.str.lower().eq("test") & raw[endpoint].lt(10)]
        assert flagged.index.tolist() == indices
        for idx, row in flagged.iterrows():
            name = row["Molecule Name"]
            assert audit.loc[name, prefix + "_relation"] == "lt" and audit.loc[name, prefix + "_log"] == 1.0
            output.append(dict(official_zero_based_index=idx, row_id=name, endpoint=endpoint,
                               printed_value=row[endpoint], analysis_upper_bound=10))
    pd.DataFrame(output).to_csv(HERE / "polaris_bound_rows.csv", index=False)


if __name__ == "__main__":
    series_metrics()
    catalogue()
    identity_counts()
    polaris_bound()
