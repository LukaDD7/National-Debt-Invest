from macroquant.walkforward import prediction_model_groups


def test_state_failures_do_not_block_unrelated_model_families():
    groups = prediction_model_groups(5)
    assert ["M0", "M1", "M2", "M3", "M4", "M9"] in groups
    assert ["M5", "M7"] in groups
    assert ["M6", "M8", "M10"] in groups
    assert ["M11"] in groups
    assert ["M12"] in groups
    models = [model for group in groups for model in group if "_K" not in model]
    assert sorted(models, key=lambda model: int(model[1:])) == [f"M{i}" for i in range(13)]


def test_nonprimary_horizons_keep_baseline_without_hmm():
    assert prediction_model_groups(1) == [["M2", "M4", "M9"], ["M8"]]
    assert prediction_model_groups(10) == [["M2", "M4", "M9"], ["M8"]]
    assert prediction_model_groups(20) == [["M2", "M4", "M9"], ["M8"]]
