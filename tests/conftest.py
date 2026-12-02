import numpy as np
import pandas as pd
import pytest

from theory_induction.vocab import quarterly_vocabulary


def random_frame_df(n: int = 64, seed: int = 0) -> pd.DataFrame:
    """Every vocabulary column filled with noise of a plausible sign/scale for its unit."""
    rng = np.random.default_rng(seed)
    v = quarterly_vocabulary()
    data = {}
    for name, col in v.columns.items():
        if col.unit == "count":
            data[name] = rng.poisson(5, n).astype(float)
        elif col.unit == "price":
            data[name] = np.exp(rng.normal(3, 0.5, n))
        elif col.unit == "return":
            data[name] = rng.normal(0.01, 0.08, n)
        else:
            data[name] = rng.normal(0.3, 0.5, n)
    return pd.DataFrame(data)


@pytest.fixture(scope="session")
def vocab():
    return quarterly_vocabulary()
