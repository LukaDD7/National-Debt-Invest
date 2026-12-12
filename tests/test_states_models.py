import numpy as np
import pandas as pd
import pytest
from hmmlearn.hmm import GaussianHMM
from sklearn.preprocessing import StandardScaler

from macroquant.models import SupervisedModel
from macroquant.states import diagonal_variances, filter_stream, forward_step, training_arrays


def fitted_hmm():
    rng = np.random.default_rng(42)
    first = rng.normal(-2, 0.2, size=(80, 2))
    second = rng.normal(2, 0.2, size=(80, 2))
    X = np.vstack([first, second])
    model = GaussianHMM(2, covariance_type="diag", n_iter=100, random_state=0, implementation="log")
    model.fit(X, lengths=[80, 80])
    return model, X


def test_hmm_training_excludes_unemitted_observations_at_cutoff():
    stream = pd.DataFrame({
        "observation_date": pd.to_datetime(["2013-12-27", "2013-12-30", "2013-12-31"]),
        "first_emitted_on": pd.to_datetime(["2013-12-27", "2014-01-02", "2013-12-31"]),
        "sequence_id": [0, 0, 0], "x": [1.0, 2.0, 3.0],
    })
    _, _, selected = training_arrays(stream, ["x"], pd.Timestamp("2007-01-01"), pd.Timestamp("2013-12-31"))
    assert selected["observation_date"].tolist() == [pd.Timestamp("2013-12-27"), pd.Timestamp("2013-12-31")]


def test_forward_matches_20_prefixes_and_score():
    model, X = fitted_hmm()
    means, variances = model.means_, diagonal_variances(model)
    for length in [20, 40]:
        for prefix in np.linspace(2, length, 10, dtype=int):
            previous = None
            norms = []
            for row in X[:prefix]:
                previous, norm = forward_step(row, means, variances, model.startprob_, model.transmat_, previous)
                norms.append(norm)
            expected = model.predict_proba(X[:prefix])[-1]
            assert np.max(np.abs(previous - expected)) <= 1e-7
            assert np.sum(norms) == pytest.approx(model.score(X[:prefix]), rel=1e-10)
    lengths = [80, 80]
    offset = 0
    total = 0
    for length in lengths:
        previous = None
        for row in X[offset:offset + length]:
            previous, norm = forward_step(row, means, variances, model.startprob_, model.transmat_, previous)
            total += norm
        offset += length
    assert abs(total - model.score(X, lengths=lengths)) <= 1e-5 * max(1, abs(model.score(X, lengths=lengths)))


def test_forward_accepts_full_covariance_through_diagonal_adapter():
    model, X = fitted_hmm()
    diagonal = diagonal_variances(model)
    model.covariance_type = "full"
    model.covars_ = np.asarray([np.diag(values) for values in diagonal])
    previous = None
    total = 0.0
    for row in X[:20]:
        previous, norm = forward_step(row, model.means_, diagonal_variances(model), model.startprob_, model.transmat_, previous)
        total += norm
    assert np.allclose(previous, model.predict_proba(X[:20])[-1])
    assert total == pytest.approx(model.score(X[:20]), rel=1e-10)


def test_forward_probabilities_and_sequence_reset():
    model, X = fitted_hmm()
    dates = pd.date_range("2020-01-01", periods=len(X))
    stream = pd.DataFrame({
        "observation_date": dates, "first_emitted_on": dates,
        "sequence_id": np.repeat([0, 1], 80), "x": X[:, 0], "y": X[:, 1],
    })
    result = filter_stream(stream, model, StandardScaler().fit(X), ["x", "y"])
    probabilities = result[["p_s0", "p_s1"]].to_numpy()
    assert np.isfinite(probabilities).all()
    assert np.allclose(probabilities.sum(axis=1), 1)
    reset, _ = forward_step(X[80], model.means_, diagonal_variances(model), model.startprob_, model.transmat_, None)
    assert np.allclose(probabilities[80], reset)


def test_scaler_fit_training_only_and_future_invariant():
    train = pd.DataFrame({"a": [1.0, 2.0], "b": [3.0, 5.0], "hmm_p_s0": [0.2, 0.4], "hmm_p_s1": [0.8, 0.6]})
    model = SupervisedModel("M2", 1.0)
    train = train.assign(**{column: [1.0, 2.0] for column in __import__("macroquant.models", fromlist=["raw_feature_columns"]).raw_feature_columns("M2") if column not in train})
    design = model.design(train, fit=True)
    assert np.allclose(model.scaler.mean_, train[__import__("macroquant.models", fromlist=["raw_feature_columns"]).raw_feature_columns("M2")].mean())
    future = train.copy()
    future.loc[1, "dy10_1"] = 100000
    first = model.design(future)[0]
    assert np.allclose(design[0], first)


def test_state_uncertainty_uses_series_registry():
    from macroquant.download import load_config
    from macroquant.state_analysis import state_uncertainty
    columns = load_config("series")["emission_columns"]
    dates = pd.date_range("2020-01-01", periods=30, freq="D")
    frame = pd.DataFrame({"observation_date": dates, "sequence_id": 0, **{column: np.linspace(-1, 1, 30) for column in columns}, **{f"p_s{k}": 0.25 for k in range(4)}})
    result = state_uncertainty(frame, 2020, "evaluation")
    assert len(result) == 36
    assert np.isfinite(result["effect"]).all()
    assert (result["n"] == 30).all()
