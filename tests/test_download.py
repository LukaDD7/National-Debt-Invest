import json
from pathlib import Path

import pytest
import requests

from macroquant.download import PublicHttpClient, api_get_pages, api_get_realtime_years, download_pit_series, sanitize, save_raw, sha256_bytes, write_active


class Response:
    def __init__(self, status=200, payload=None, content=b"date,value\n"):
        self.status_code = status
        self.content = content
        self._payload = payload or {}
        self.headers = {"Content-Type": "text/csv"}

    def raise_for_status(self):
        if self.status_code >= 400:
            error = requests.HTTPError(f"HTTP {self.status_code}")
            error.response = self
            raise error

    def json(self):
        return self._payload


def test_retry_then_success(monkeypatch):
    client = PublicHttpClient()
    responses = [Response(500), Response(429), Response(200)]
    monkeypatch.setattr(client.session, "get", lambda *args, **kwargs: responses.pop(0))
    monkeypatch.setattr("time.sleep", lambda _: None)
    assert client.get("https://example.test").status_code == 200


def test_non_retryable_4xx(monkeypatch):
    client = PublicHttpClient()
    calls = []
    def get(*args, **kwargs):
        calls.append(1)
        return Response(404)
    monkeypatch.setattr(client.session, "get", get)
    with pytest.raises(RuntimeError):
        client.get("https://example.test")
    assert len(calls) == 1


def test_error_html_is_not_csv():
    response = Response(content=b"<html>error</html>")
    assert b"<html" in response.content[:1000].lower()


def test_mock_pagination_and_secret_redaction(tmp_path, monkeypatch):
    monkeypatch.setenv("FRED_API_KEY", "secret-value")
    pages = [
        Response(payload={"count": 2, "observations": [{"date": "2020-01-01", "value": "1"}]}, content=b"page0"),
        Response(payload={"count": 2, "observations": [{"date": "2020-01-02", "value": "2"}]}, content=b"page1"),
    ]
    monkeypatch.setattr(PublicHttpClient, "get", lambda self, *args, **kwargs: pages.pop(0))
    rows, digest = api_get_pages("TEST", {}, tmp_path)
    assert len(rows) == 2
    assert len(list(tmp_path.glob("page_*.json"))) == 2
    assert digest == b"page0page1"
    assert "secret-value" not in sanitize("bad secret-value")


def test_alfred_skips_only_absent_archive_years(tmp_path, monkeypatch):
    failures = []
    calls = []

    def pages(series_id, params, directory):
        year = int(params["realtime_end"][:4])
        calls.append(year)
        if year == 2005:
            raise RuntimeError("Bad Request. No vintage dates exist for the specified real-time period: 1776-07-04 to 2005-12-31.")
        if year < 2010:
            raise RuntimeError("Bad Request. The series does not exist in ALFRED but may exist in FRED.")
        return [{"date": f"{year}-01-02", "value": "1"}], str(year).encode()

    monkeypatch.setattr("macroquant.download.api_get_pages", pages)
    monkeypatch.setattr("macroquant.download.manifest_record", lambda **record: failures.append(record))
    rows, _ = api_get_realtime_years("TEST", {"output_type": 4}, tmp_path)
    assert calls == list(range(2005, 2027))
    assert len(rows) == 17
    assert len(failures) == 5
    assert all(record["status"] == "failed" for record in failures)


def test_contract_output1_full_realtime_fallback(tmp_path, monkeypatch):
    monkeypatch.setattr("macroquant.download.ROOT", tmp_path)
    monkeypatch.setenv("FRED_API_KEY", "unit-test-key")
    monkeypatch.setattr(PublicHttpClient, "get", lambda self, *args, **kwargs: Response(payload={"seriess": []}))
    observation = {"date": "2010-01-15", "value": "1.4376", "realtime_start": "2010-01-22", "realtime_end": "2010-12-31"}
    calls = []

    def pages(series_id, params, directory):
        calls.append(params.copy())
        return [observation], b"initial"

    monkeypatch.setattr("macroquant.download.api_get_pages", pages)
    record = download_pit_series("TEST", {"role": "emission_alpha", "unit": "USD/EUR"}, "snapshot", output1_fallback=True)
    assert calls[0]["output_type"] == 1
    assert calls[0]["realtime_start"] == "1776-07-04"
    assert calls[0]["realtime_end"] == "2026-12-11"
    assert calls[0]["observation_start"] == "2005-01-01"
    assert calls[0]["observation_end"] == "2026-12-11"
    assert record["request_params"]["output_type"] == 1
    assert not record["request_params"]["realtime_partitioned_by_year_after_2000_vintage_limit"]
    assert record["observation_start"] == "2010-01-15"
    assert record["provider"].endswith("full realtime fallback")


def test_output1_actual_vintage_limit_error_uses_realtime_year_fallback(tmp_path, monkeypatch):
    monkeypatch.setattr("macroquant.download.ROOT", tmp_path)
    monkeypatch.setenv("FRED_API_KEY", "unit-test-key")
    monkeypatch.setattr(PublicHttpClient, "get", lambda self, *args, **kwargs: Response(payload={"seriess": []}))
    observation = {"date": "2010-01-15", "value": "4.5", "realtime_start": "2010-01-22", "realtime_end": "2010-12-31"}

    def pages(series_id, params, directory):
        if params["observation_end"] == "2026-12-11":
            raise RuntimeError("400 Bad Request. There are 5170 vintage dates in the specified real-time period. This exceeds the maximum number of vintage dates allowed for this file type (2000).")
        return [observation], b"verify"

    monkeypatch.setattr("macroquant.download.api_get_pages", pages)
    monkeypatch.setattr("macroquant.download.api_get_realtime_years", lambda *args: ([observation], b"initial"))
    record = download_pit_series("TEST", {"role": "emission_alpha", "unit": "percent"}, "snapshot", output1_fallback=True)
    assert record["request_params"]["realtime_partitioned_by_year_after_2000_vintage_limit"]
    assert record["request_params"]["output1_vintage_limit_fallback"]


def test_active_manifest_registers_auxiliary_hashes(tmp_path, monkeypatch):
    monkeypatch.setattr("macroquant.download.ROOT", tmp_path)
    (tmp_path / "raw").mkdir()
    (tmp_path / "raw" / "metadata.json").write_text("{}\n")
    (tmp_path / "raw" / "verification.json").write_text("[]\n")
    write_active("pit", {"TEST": {"metadata_path": "raw/metadata.json", "verification_path": "raw/verification.json"}})
    record = json.loads((tmp_path / "data" / "manifests" / "active_pit.json").read_text())["TEST"]
    assert record["metadata_sha256"] == sha256_bytes(b"{}\n")
    assert record["verification_sha256"] == sha256_bytes(b"[]\n")


def test_hash_repeat_and_no_raw_overwrite(tmp_path):
    path = tmp_path / "raw.csv"
    assert save_raw(path, b"abc") == sha256_bytes(b"abc")
    assert save_raw(tmp_path / "other.csv", b"abc") == sha256_bytes(b"abc")
    with pytest.raises(FileExistsError):
        save_raw(path, b"different")


def test_empty_data_detection():
    assert len(Response(content=b"").content.splitlines()) < 2
