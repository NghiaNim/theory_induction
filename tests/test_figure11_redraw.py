"""scripts/figure11.py --redraw DIR: re-render figure11.png from figure11.json (and the paired test in scores.json)
without the panel, so finished Sherlock runs can be redrawn on the laptop."""
import importlib.util
import json
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]


def load_script():
    spec = importlib.util.spec_from_file_location("figure11_script", REPO / "scripts" / "figure11.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def test_redraw_rewrites_the_png_from_the_json(tmp_path):
    bars = [{"name": "sticky", "group": "known", "r2": 0.168, "ci": [0.141, 0.191], "params": {}},
            {"name": "R1 far horizon revision excess over sticky", "group": "induced", "r2": 0.174,
             "ci": [0.146, 0.200], "params": {"c1": 0.1}}]
    spec = {"bars": bars, "five_known_combined": 0.183}
    (tmp_path / "figure11.json").write_text(json.dumps(spec))
    paired = {"best_induced_vs_sticky": {"theory": bars[1]["name"], "vs": "sticky", "diff": 0.0058,
                                         "ci": [-0.0067, 0.019], "p": 0.391, "n_draws": 200}}
    (tmp_path / "scores.json").write_text(json.dumps({"paired": paired}))
    load_script().main(["--redraw", str(tmp_path)])
    assert (tmp_path / "figure11.png").stat().st_size > 1000
    assert json.loads((tmp_path / "figure11.json").read_text())["bars"] == bars  # the data are untouched


def test_redraw_works_without_scores_json(tmp_path):
    spec = {"bars": [{"name": "sticky", "group": "known", "r2": 0.168, "ci": [0.141, 0.191], "params": {}}],
            "five_known_combined": None}
    (tmp_path / "figure11.json").write_text(json.dumps(spec))
    load_script().main(["--redraw", str(tmp_path)])
    assert (tmp_path / "figure11.png").stat().st_size > 1000
