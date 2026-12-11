"""Outcome-informed finite-panel limits for selective ascertainment.

When both frozen predictions and every true HLM are known, each molecule has
a fixed difference d in absolute log10 error (model minus comparator). If m
molecules remain observed, the sharp minimum observed mean is the mean of the
m smallest d and the attainable maximum uses the m largest. Tied boundary
values can be exchanged without changing either extremum.

The threshold is the smallest number hidden, leaving >=1 observed, for which
one can obtain a mean distinctly on the opposite side of zero. A tie at zero
is not a reversal. These limits require all human outcomes and say nothing
about how likely that choice of missing labels is. Identification bounds,
which constrain the *full* mean when hidden outcomes are unknown, are
computed separately by simulate_missingness.py.
"""
from itertools import combinations
from math import fsum
from pathlib import Path

import numpy as np
import pandas as pd


HERE = Path(__file__).resolve().parent
PROJECT = HERE.parent
CONTRASTS = (
    ("gnn_mouse_direct", "gnn_structure"),
    ("rf_mouse", "rf_structure"),
    ("foundation_mouse", "foundation_structure"),
    ("gnn_mouse_direct", "mouse_linear"),
    ("gnn_mouse_residual", "mouse_linear"),
    ("rf_mouse", "mouse_linear"),
    ("foundation_mouse", "mouse_linear"),
    ("gnn_mouse_direct", "rf_mouse"),
)


def limits(sorted_d, n_observed):
    return (fsum(sorted_d[:n_observed]) / n_observed,
            fsum(sorted_d[-n_observed:]) / n_observed)


def reverses(full, lo, hi):
    return (full < 0 and hi > 0) or (full > 0 and lo < 0)


def check_sorting():
    for values in ((2., -3., -5., 2., 1.), (3., 3., -1.), (0., 1., -1.), (0., 0., 0.)):
        ordered = sorted(values)
        for n in range(1, len(values)+1):
            means = [fsum(v)/n for v in combinations(values, n)]
            assert limits(ordered, n) == (min(means), max(means))
    assert not reverses(-1., -4., 0.)
    assert not reverses(1., 0., 4.)
    assert not reverses(0., -3., 3.)
    assert reverses(-1., -4., 1.) and reverses(1., -1., 4.)


def main():
    check_sorting()
    foundation = pd.read_csv(PROJECT/'foundation/predictions.csv',
                             dtype={'row_id':str})
    rows = []
    thresholds = []
    for campaign, expected in [('expansion',515), ('asap',95)]:
        base = pd.read_csv(PROJECT/'evaluation'/campaign/'compound_results.csv',
                           dtype={'row_id':str}).sort_values('row_id')
        embed = foundation[foundation.dataset.eq(campaign)]
        assert set(base.row_id)==set(embed.row_id)
        data = base.merge(embed[['row_id','structure_key','human_log','foundation_mouse','foundation_structure']],
                          on='row_id',validate='one_to_one',suffixes=('','_encoder'))
        assert len(data)==expected and data.structure_key.eq(data.structure_key_encoder).all()
        np.testing.assert_allclose(data.human_log,data.human_log_encoder,rtol=0,atol=1e-12)
        for model, reference in CONTRASTS:
            d=(data[model]-data.human_log).abs()-(data[reference]-data.human_log).abs()
            assert np.isfinite(d).all()
            ordered=sorted(d)
            n=len(ordered)
            full=fsum(ordered)/n
            common=dict(campaign=campaign, model=model, reference=reference, n_total=n, full_delta=full)
            minimum=None
            threshold_lo=threshold_hi=None
            for hidden in range(1,n):
                lo,hi=limits(ordered,n-hidden)
                if reverses(full,lo,hi):
                    minimum,threshold_lo,threshold_hi=hidden,lo,hi
                    prevlo,prevhi=limits(ordered,n-hidden+1)
                    assert not reverses(full,prevlo,prevhi)
                    break
            thresholds.append(dict(**common, min_hidden_for_strict_reversal=minimum,
                                   min_hidden_fraction=(minimum/n if minimum else None),
                                   threshold_observed_delta_min=threshold_lo,
                                   threshold_observed_delta_max=threshold_hi,
                                   threshold_status=('attainable' if minimum else
                                                     'no_direction' if full==0 else 'unattainable')))
            for pct in (10,20,40,60,80):
                # Half-up rounding, avoiding a floating-point .5 ambiguity.
                hidden=(pct*n+50)//100
                lo,hi=limits(ordered,n-hidden)
                assert lo <= full <= hi
                possible=reverses(full,lo,hi)
                assert possible==(minimum is not None and hidden>=minimum)
                rows.append(dict(**common,missing_rate=pct/100,n_hidden=hidden,n_observed=n-hidden,
                                 oracle_observed_delta_min=lo,oracle_observed_delta_max=hi,
                                 strict_reversal_attainable=possible))
    pd.DataFrame(rows).to_csv(HERE/'selection_envelope.csv',index=False)
    pd.DataFrame(thresholds).to_csv(HERE/'selection_thresholds.csv',index=False)


if __name__=='__main__':
    main()
