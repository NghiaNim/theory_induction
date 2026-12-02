import numpy as np
import pandas as pd

from theory_induction.vocab import ROLES, UNITS, admitted_columns


def test_sizes_match_fig_a8(vocab):
    assert len(vocab.columns) == 765
    assert len(vocab.families) == 89


def test_family_ordering(vocab):
    sticky = vocab.families["WALK__theory_sticky_q"]
    assert sticky.members[0] == "theory_sticky_q_b0qtr"
    assert len(sticky.members) == 13
    assert vocab.families["WALK__Fq2"].members == tuple(f"Fq2_b{n}qtr" for n in range(1, 13))
    assert vocab.families["LADDER__aq__b3__q"].members == ("F_aq_q1_b3mo", "F_aq_q2_b3mo", "F_aq_q3_b3mo")
    assert vocab.families["LADDER__aq__b3__q"].kind == "horizon"
    assert vocab.families["YHAT_Q"].members == ("yhat_q_h1_b0qtr", "yhat_q_h2_b0qtr", "yhat_q_h3_b0qtr")
    assert vocab.families["WALK__yhat_q_h1"].kind == "machine"
    assert vocab.families["WALK__ret_t"].kind == "lag"


def test_units_and_roles(vocab):
    assert vocab.columns["numup_aq_q1_b0mo"].unit == "count"
    assert vocab.columns["ret_t_b1mo"].unit == "return"
    assert vocab.columns["prc_t_b1mo"].unit == "price"
    assert vocab.columns["fe_q_b1qtr"].unit == "eps"
    assert vocab.columns["fe_q_b1qtr"].role == "forecast_error"
    assert vocab.columns["theory_sticky_q_b0qtr"].role == "theory_revision"
    assert vocab.columns["yhat_q_h2_b0qtr"].role == "ml_estimate"
    assert vocab.columns["stdev_aq_y1_b4mo"].role == "dispersion"
    assert vocab.columns["Fq2_b1qtr"].lag == 1 and vocab.columns["Fq2_b1qtr"].lag_unit == "qtr"
    assert all(c.role in ROLES for c in vocab.columns.values())
    assert all(c.unit in UNITS for c in vocab.columns.values())


def test_family_members_are_columns(vocab):
    for fam in vocab.families.values():
        assert len(fam.members) >= 2
        for m in fam.members:
            assert m in vocab.columns


def test_restrict_drops_members_and_short_families(vocab):
    admitted = [c for c in vocab.columns if c not in {"fe_q_b2qtr", "Fq2_b5qtr"} and not c.startswith("Fy1_")]
    r = vocab.restrict(admitted)
    assert "fe_q_b2qtr" not in r.columns and len(r.columns) == 765 - 2 - 8
    assert r.families["WALK__fe_q"].members == tuple(f"fe_q_b{n}qtr" for n in range(1, 13) if n != 2)
    assert "WALK__Fy1" not in r.families
    assert all(len(f.members) >= 2 for f in r.families.values())


def test_admitted_columns_screen(vocab):
    df = pd.DataFrame({c: np.ones(10) for c in vocab.columns})
    df.loc[:5, "fe_q_b2qtr"] = np.nan  # 60% missing -> fails
    df.loc[:4, "fe_q_b3qtr"] = np.nan  # 50% missing -> passes (non-missing on at least half)
    adm = admitted_columns(df, vocab)
    assert "fe_q_b2qtr" not in adm and "fe_q_b3qtr" in adm
