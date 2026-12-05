"""scripts/build_theories.py end to end on the raw fixture: the completed panel has all 765 vocabulary columns."""
import json
import subprocess
import sys
from pathlib import Path

import numpy as np
import pandas as pd

from raw_fixture import CRSP_MONTHS, PERMNO, make_raw
from theory_induction.panel import PanelConfig, build_panel
from theory_induction.vocab import quarterly_vocabulary

REPO = Path(__file__).resolve().parents[1]


def firm_ratio() -> pd.DataFrame:
    rows = []
    for permno in PERMNO.values():
        for i, m in enumerate(CRSP_MONTHS):
            rows.append({"gvkey": "001000", "permno": float(permno), "adate": None, "qdate": None,
                         "public_date": m.end_time.strftime("%Y-%m-%d"), "bm": 0.5 + 0.01 * i,
                         "roa": 0.01 * (permno % 7), "peg_1yrforward": 1.0, "peg_ltgforward": 1.0,
                         "ticker": "T", "cusip": "0"})
    return pd.DataFrame(rows)


def test_build_theories_completes_the_panel(tmp_path):
    raw = make_raw() | {"wrdsapps_finratio.firm_ratio": firm_ratio()}
    for table, df in raw.items():
        (tmp_path / "raw" / table).mkdir(parents=True)
        df.to_parquet(tmp_path / "raw" / table / "all.parquet", index=False)
    build_panel(make_raw(), PanelConfig()).to_parquet(tmp_path / "panel.parquet", index=False)
    out = tmp_path / "theories" / "panel_full.parquet"
    res = subprocess.run([sys.executable, str(REPO / "scripts" / "build_theories.py"), "--panel",
                          str(tmp_path / "panel.parquet"), "--raw", str(tmp_path / "raw"), "--out", str(out)],
                         capture_output=True, text=True, cwd=REPO)
    assert res.returncode == 0, res.stderr
    full = pd.read_parquet(out)
    missing = [c for c in quarterly_vocabulary().columns if c not in full.columns]
    assert not missing, missing[:5]
    assert any(c.startswith("fr_bm_") for c in full.columns)
    assert {"win_epsq_trend13", "win_fr_bm_trend12", "win_fr_roa_vol2"} <= set(full.columns)  # Table A1 windows
    trained = full["fold"].between(1, 5)
    assert full.loc[trained, "yhat_q_h1_b0qtr"].notna().any()
    assert full.loc[~trained, "yhat_q_h1_b0qtr"].isna().all()  # holdout and non-panel firms: never predicted
    known = json.loads((out.parent / "known.json").read_text())
    assert {"fire", "adaptive", "sticky", "diagnostic", "constant_gain", "all_five"} <= set(known)
    assert all({"pooled_cv", "fold5"} <= set(v) for v in known.values() if isinstance(v, dict))
    assert np.isfinite(known["sticky"]["pooled_cv"]) or known["sticky"]["pooled_cv"] is None
