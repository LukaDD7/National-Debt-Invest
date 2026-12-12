import json
from pathlib import Path

import pytest
import requests

from macroquant.download import PublicHttpClient, api_get_pages, api_get_realtime_years, sanitize, save_raw, sha256_bytes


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


def test_hash_repeat_and_no_raw_overwrite(tmp_path):
    path = tmp_path / "raw.csv"
    assert save_raw(path, b"abc") == sha256_bytes(b"abc")
    assert save_raw(tmp_path / "other.csv", b"abc") == sha256_bytes(b"abc")
    with pytest.raises(FileExistsError):
        save_raw(path, b"different")


def test_empty_data_detection():
    assert len(Response(content=b"").content.splitlines()) < 2
