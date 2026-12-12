import numpy as np
import pandas as pd

from macroquant.availability import replay_prefix
from macroquant.calendar import availability_after_sessions, nyse_sessions
from macroquant.download import proxy_lag, source_track
from macroquant.features import add_emissions


def test_proxy_lag_tracks_share_only_raw_download():
    assert source_track("proxy_lag1") == "proxy"
    assert source_track("proxy_lag10") == "proxy"
    assert proxy_lag("proxy_lag1") == 1
    assert proxy_lag("proxy_lag10") == 10
    assert proxy_lag("pit") is None


def test_future_record_invisible_and_late_no_rewrite():
    sessions = nyse_sessions("2020-01-01", "2020-01-15")
    stream = pd.DataFrame({
        "observation_date": [sessions[0], sessions[1], sessions[2]],
        "first_emitted_on": [sessions[3], sessions[2], sessions[3]],
    })
    visible = replay_prefix(stream, sessions[2])
    assert visible["observation_date"].tolist() == [sessions[1]]
    visible = replay_prefix(stream, sessions[3])
    assert visible["observation_date"].tolist() == [sessions[1], sessions[2]]


def test_availability_is_fifth_session_after_observation():
    sessions = nyse_sessions("2020-01-01", "2020-01-31")
    result = availability_after_sessions(pd.Series([sessions[0]]), 5, sessions)
    assert result.iloc[0] == sessions[5]


def test_negative_oil_asinh_and_bp_formula():
    sessions = nyse_sessions("2020-04-16", "2020-04-22")
    dates = sessions[:2]
    stream = pd.DataFrame({
        "observation_date": dates, "first_emitted_on": dates, "sequence_id": [0, 0],
        "wti": [10.0, -5.0], "brent": [20.0, 21.0], "eurusd": [1.1, 1.0], "vix": [20.0, 40.0],
        "y2": [1.0, 1.1], "real10": [0.5, 0.6], "bei5": [1.2, 1.3], "y10": [1.5, 1.6], "y30": [2, 2.1],
    })
    index = pd.date_range("2020-04-16", "2020-04-22", tz="America/New_York")
    spy = pd.DataFrame({"Open": 100.0, "High": 101.0, "Low": 99.0, "Close": 100.0, "Adj Close": 100.0, "Volume": 1000, "Dividends": 0.0, "Stock Splits": 0.0}, index=index)
    result = add_emissions(stream, spy)
    assert result.loc[1, "oil_wti"] == np.arcsinh(-5 / 20) - np.arcsinh(10 / 20)
    assert np.isclose(result.loc[1, "dy2"], 10)
    assert result.loc[1, "usd_proxy"] == -np.log(1.0 / 1.1)
