"""scripts/attach_mhat.py: reuse an earlier m-hat on a rebuilt panel with the same rows (pipeline design)."""
import subprocess
import sys
from pathlib import Path

import numpy as np
import pandas as pd

REPO = Path(__file__).resolve().parents[1]


def panels(n=40, seed=0):
    rng = np.random.default_rng(seed)
    keys = pd.DataFrame({"ticker": np.repeat(["A", "B"], n // 2),
                         "pends": pd.date_range("2010-03-31", periods=n // 2, freq="QE").tolist() * 2})
    keys["stmt"] = keys["pends"] + pd.Timedelta(days=75)
    new = keys.assign(yhat_q_h1_b0qtr=rng.normal(size=n), dF=rng.normal(size=n))
    old = keys.assign(mhat=rng.normal(size=n)).sample(frac=1.0, random_state=1)  # different row order
    old.loc[old.index[:3], "mhat"] = np.nan
    return new, old


def run(tmp_path, new, old):
    new.to_parquet(tmp_path / "new.parquet", index=False)
    old.to_parquet(tmp_path / "old.parquet", index=False)
    out = tmp_path / "out.parquet"
    r = subprocess.run([sys.executable, str(REPO / "scripts" / "attach_mhat.py"), "--panel", str(tmp_path / "new.parquet"),
                        "--mhat-from", str(tmp_path / "old.parquet"), "--out", str(out)],
                       capture_output=True, text=True)
    return r, out


def test_attach_copies_mhat_matched_on_keys(tmp_path):
    new, old = panels()
    r, out = run(tmp_path, new, old)
    assert r.returncode == 0, r.stderr
    got = pd.read_parquet(out)
    assert list(got.columns[:-1]) == list(new.columns) and got.columns[-1] == "mhat"
    want = new.merge(old, on=["ticker", "pends", "stmt"], how="left")["mhat"].to_numpy()
    np.testing.assert_array_equal(np.isnan(got["mhat"].to_numpy()), np.isnan(want))
    np.testing.assert_allclose(got["mhat"].dropna().to_numpy(), want[~np.isnan(want)])
    assert "37" in r.stdout  # rows with a finite m-hat


def test_attach_refuses_panels_with_different_rows(tmp_path):
    new, old = panels()
    r, out = run(tmp_path, new, old.iloc[:-1])
    assert r.returncode != 0 and not out.exists()
    old2 = old.copy()
    old2.loc[old2.index[0], "ticker"] = "Z"
    r, out = run(tmp_path, new, old2)
    assert r.returncode != 0 and not out.exists()
