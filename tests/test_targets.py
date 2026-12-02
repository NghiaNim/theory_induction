from theory_induction.targets import check, load_targets


def test_targets_load():
    targets = load_targets()
    for tid in ["D1_firm_quarters", "K1_sticky", "K2_all_five", "K3_mhat",
                "T1_bad_news_sticky", "T5_all_ten", "S2_rf_auc"]:
        assert tid in targets
    assert targets["K1_sticky"].value == 0.183
    for t in targets.values():
        assert t.tol > 0
        assert t.source


def test_check_uses_tolerance():
    targets = load_targets()
    assert targets["K1_sticky"].tol == 0.02
    assert check("K1_sticky", 0.19)
    assert not check("K1_sticky", 0.21)
