"""Post-primary sensitivity: reveal the originally recorded quantitative or censored HLM result."""
from pathlib import Path
import numpy as np
import pandas as pd
from run_audit import CAMPAIGNS, MODELS, N_REPLAY, SEED, inputs, interval_scores, order_by_width


def envelope(order, weights, low, high):
    n = len(order)
    rest = np.r_[np.cumsum(weights[order][::-1])[::-1],0.]
    lower = (np.r_[0., np.cumsum(low[order])]-rest)/n
    upper = (np.r_[0., np.cumsum(high[order])]+rest)/n
    assert np.all(np.diff(lower)>=-1e-12) and np.all(np.diff(upper)<=1e-12)
    np.testing.assert_allclose([lower[-1],upper[-1]],[low.mean(),high.mean()],atol=1e-12)
    certified = np.flatnonzero((upper < -1e-12) | (lower > 1e-12))
    return lower,upper,int(certified[0]) if len(certified) else np.nan


def main():
    results = []
    for dataset in CAMPAIGNS:
        for arch in MODELS:
            source = inputs(dataset,arch)
            frame = source.loc[source.mouse_available & source.human_relation.isin(["eq","lt","gt"])].reset_index(drop=True)
            bounds = np.array([interval_scores(r.human_relation,r.human_log,r.baseline,r.policy)[2:4]
                               for r in frame.itertuples()])
            weights = frame.w.to_numpy()
            order = order_by_width(frame).index.to_numpy()
            lo,hi,first = envelope(order,weights,*bounds.T)
            rng = np.random.default_rng(SEED)
            random_stops = [envelope(rng.permutation(len(frame)),weights,*bounds.T)[-1] for _ in range(N_REPLAY)]
            q25,med,q75 = np.nanpercentile(random_stops,[25,50,75])
            results.append({"dataset":dataset,"architecture":arch,"n":len(frame),
                            "n_exact":int(frame.human_relation.eq("eq").sum()),"n_lt":int(frame.human_relation.eq("lt").sum()),
                            "n_gt":int(frame.human_relation.eq("gt").sum()),"final_low":lo[-1],"final_high":hi[-1],
                            "ranked_first_k":first,"uniform_q25":q25,"uniform_median":med,"uniform_q75":q75,"n_draws":N_REPLAY})
    df = pd.DataFrame(results)
    df.to_csv(Path(__file__).with_name("censor_replay.csv"),index=False)
    print(df.to_string(index=False))


if __name__=="__main__":
    main()

