from __future__ import annotations

import hashlib
import json
import os
import subprocess
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import pandas as pd
import requests
import yaml

ROOT = Path(__file__).resolve().parents[2]
FRED_GRAPH = "https://fred.stlouisfed.org/graph/fredgraph.csv"
FRED_API = "https://api.stlouisfed.org/fred"


def source_track(track: str) -> str:
    if track not in {"proxy", "pit", "proxy_lag1", "proxy_lag10"}:
        raise ValueError(f"Unknown research track: {track}")
    return "pit" if track == "pit" else "proxy"


def track_from_run(run_id: str) -> str:
    return run_id.rsplit("_", 1)[0]


def proxy_lag(track: str) -> int | None:
    source_track(track)
    return int(track.removeprefix("proxy_lag")) if track.startswith("proxy_lag") else None


def load_config(name: str = "base") -> dict[str, Any]:
    with (ROOT / "config" / f"{name}.yaml").open() as handle:
        return yaml.safe_load(handle)


def utc_now() -> str:
    return datetime.now(timezone.utc).isoformat()


def sha256_bytes(value: bytes) -> str:
    return hashlib.sha256(value).hexdigest()


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def atomic_json(path: Path, value: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(value, indent=2, sort_keys=True, default=str) + "\n")
    temporary.replace(path)


def sanitize(message: Any) -> str:
    text = str(message)
    key = os.environ.get("FRED_API_KEY")
    if key:
        text = text.replace(key, "[REDACTED]")
    return text


class PublicHttpClient:
    def __init__(self, minimum_interval: float = 0.0):
        self.session = requests.Session()
        self.minimum_interval = minimum_interval
        self.last_request = 0.0

    def get(self, url: str, params: dict[str, Any] | None = None) -> requests.Response:
        last_error: Exception | None = None
        for attempt in range(5):
            elapsed = time.monotonic() - self.last_request
            if elapsed < self.minimum_interval:
                time.sleep(self.minimum_interval - elapsed)
            try:
                response = self.session.get(url, params=params, timeout=60)
                self.last_request = time.monotonic()
                if response.status_code == 429 or response.status_code >= 500:
                    raise requests.HTTPError(f"retryable HTTP {response.status_code}")
                response.raise_for_status()
                return response
            except (requests.RequestException, OSError) as exc:
                last_error = exc
                if isinstance(exc, requests.HTTPError) and exc.response is not None:
                    status = exc.response.status_code
                    if 400 <= status < 500 and status != 429:
                        break
                if attempt < 4:
                    time.sleep(2 ** (attempt + 1))
        body = getattr(response, "text", "")[:2000] if "response" in locals() else ""
        raise RuntimeError(sanitize(f"GET failed after retries: {url}: {last_error}; response={body}"))


def manifest_record(**kwargs: Any) -> None:
    path = ROOT / "data" / "manifests" / "sources.jsonl"
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a") as handle:
        handle.write(json.dumps(kwargs, sort_keys=True, default=str) + "\n")


def save_raw(path: Path, content: bytes) -> str:
    if path.exists():
        raise FileExistsError(f"Refusing to overwrite raw data: {path}")
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(content)
    return sha256_bytes(content)


def previous_successes(track: str) -> dict[str, dict[str, Any]]:
    path = ROOT / "data" / "manifests" / "sources.jsonl"
    if not path.exists():
        return {}
    records: dict[str, dict[str, Any]] = {}
    with path.open() as handle:
        for line in handle:
            record = json.loads(line)
            if record.get("track") in {track, "both"} and record.get("status") == "success":
                records[record["source_id"]] = record
    return records


def write_active(track: str, records: dict[str, dict[str, Any]]) -> None:
    for record in records.values():
        for path_key, hash_key in [("parquet_path", "parquet_sha256"), ("metadata_path", "metadata_sha256"), ("verification_path", "verification_sha256")]:
            if path_key in record and (ROOT / record[path_key]).is_file():
                record[hash_key] = sha256_file(ROOT / record[path_key])
    atomic_json(ROOT / "data" / "manifests" / f"active_{track}.json", records)


def active_manifest(track: str) -> dict[str, dict[str, Any]]:
    path = ROOT / "data" / "manifests" / f"active_{track}.json"
    if not path.exists():
        raise FileNotFoundError(f"Run download --track {track} first: {path}")
    return json.loads(path.read_text())


def download_fred_snapshot(
    series_id: str,
    metadata: dict[str, Any],
    snapshot_id: str,
    client: PublicHttpClient,
) -> dict[str, Any]:
    params = {"id": series_id, "cosd": "2005-01-01", "coed": "2026-12-11"}
    response = client.get(FRED_GRAPH, params=params)
    content_type = response.headers.get("Content-Type", "")
    if b"<html" in response.content[:1000].lower() or "csv" not in content_type.lower():
        raise ValueError(f"{series_id}: response is not CSV")
    header = response.text.splitlines()[0].split(",")
    if len(header) != 2 or header[0] not in {"DATE", "observation_date"} or header[1] != series_id:
        raise ValueError(f"{series_id}: unexpected CSV header {header}")
    if len(response.text.splitlines()) < 2:
        raise ValueError(f"{series_id}: empty CSV")
    path = ROOT / "data" / "raw" / "fred_snapshot" / snapshot_id / f"{series_id}.csv"
    digest = save_raw(path, response.content)
    frame = pd.read_csv(path)
    values = frame[series_id].replace(".", pd.NA).dropna()
    record = {
        "source_id": series_id,
        "track": "proxy",
        "url_without_secret": FRED_GRAPH,
        "request_params": params,
        "retrieved_at_utc": utc_now(),
        "observation_start": frame.iloc[0, 0],
        "observation_end": frame.iloc[-1, 0],
        "latest_nonmissing_observation": frame.loc[values.index[-1], frame.columns[0]] if len(values) else None,
        "source_frequency": "daily" if metadata["role"] != "monthly_external_validation" else "monthly",
        "unit": metadata["unit"],
        "provider": "FRED current snapshot",
        "raw_path": str(path.relative_to(ROOT)),
        "sha256": digest,
        "row_count": len(frame),
        "status": "success",
        "error": None,
        "license_note": "FRED public research data; source-specific terms apply",
        "vintage_or_commit": snapshot_id,
    }
    manifest_record(**record)
    return record


def yahoo_download(ticker: str, snapshot_id: str) -> dict[str, Any]:
    import yfinance as yf

    frame = yf.Ticker(ticker).history(
        start="2005-01-01",
        end="2026-12-12",
        interval="1d",
        auto_adjust=False,
        back_adjust=False,
        actions=True,
        repair=False,
        keepna=True,
        prepost=False,
        rounding=False,
        timeout=30,
        raise_errors=True,
    )
    required = ["Open", "High", "Low", "Close", "Adj Close", "Volume", "Dividends", "Stock Splits"]
    if frame.empty or any(column not in frame for column in required):
        raise ValueError(f"{ticker}: empty data or missing columns")
    if (frame["Stock Splits"].fillna(0) != 0).any():
        raise ValueError(f"{ticker}: nonzero stock split requires investigation")
    path = ROOT / "data" / "raw" / "yahoo" / snapshot_id
    path.mkdir(parents=True, exist_ok=True)
    csv_path = path / f"{ticker}.csv"
    parquet_path = path / f"{ticker}.parquet"
    if csv_path.exists() or parquet_path.exists():
        raise FileExistsError("Refusing to overwrite Yahoo raw data")
    frame.to_csv(csv_path, index_label="date")
    frame.to_parquet(parquet_path, index=True)
    content_digest = sha256_file(csv_path)
    record = {
        "source_id": ticker,
        "track": "both",
        "url_without_secret": f"https://finance.yahoo.com/quote/{ticker}/history/",
        "request_params": {
            "start": "2005-01-01", "end": "2026-12-12", "interval": "1d",
            "auto_adjust": False, "back_adjust": False, "actions": True,
            "repair": False, "keepna": True, "prepost": False, "rounding": False,
        },
        "retrieved_at_utc": utc_now(),
        "observation_start": str(frame.index.min()),
        "observation_end": str(frame.index.max()),
        "source_frequency": "daily",
        "unit": "USD/share",
        "provider": "Yahoo Finance via yfinance",
        "raw_path": str(csv_path.relative_to(ROOT)),
        "parquet_path": str(parquet_path.relative_to(ROOT)),
        "sha256": content_digest,
        "parquet_sha256": sha256_file(parquet_path),
        "row_count": len(frame),
        "status": "success",
        "error": None,
        "license_note": "Yahoo public research interface; not an official exchange historical quote service",
        "vintage_or_commit": snapshot_id,
    }
    manifest_record(**record)
    return record


def api_get_pages(series_id: str, params: dict[str, Any], directory: Path) -> tuple[list[dict[str, Any]], bytes]:
    key = os.environ.get("FRED_API_KEY")
    if not key:
        raise RuntimeError("FRED_API_KEY is required for Track B")
    client = PublicHttpClient(minimum_interval=0.75)
    offset = 0
    observations: list[dict[str, Any]] = []
    combined = bytearray()
    while True:
        request_params = dict(params)
        request_params.update({"series_id": series_id, "file_type": "json", "api_key": key, "limit": 1000, "offset": offset})
        response = client.get(f"{FRED_API}/series/observations", params=request_params)
        payload = response.json()
        if "error_code" in payload:
            raise RuntimeError(sanitize(payload.get("error_message", payload)))
        page = payload.get("observations", [])
        observations.extend(page)
        combined.extend(response.content)
        save_raw(directory / f"page_{offset:06d}.json", response.content)
        count = int(payload.get("count", len(observations)))
        offset += len(page)
        if not page or offset >= count:
            break
    return observations, bytes(combined)


def nearest_verification_dates(series_id: str) -> list[str]:
    active = ROOT / "data" / "manifests" / "active_proxy.json"
    if not active.exists():
        return [f"{year}-01-15" for year in [2007, 2010, 2015, 2020, 2025]]
    records = json.loads(active.read_text())
    if series_id not in records:
        return [f"{year}-01-15" for year in [2007, 2010, 2015, 2020, 2025]]
    frame = pd.read_csv(ROOT / records[series_id]["raw_path"])
    dates = pd.to_datetime(frame.iloc[:, 0])
    return [str(dates.iloc[(dates - pd.Timestamp(f"{year}-01-15")).abs().argmin()].date()) for year in [2007, 2010, 2015, 2020, 2025]]


def is_missing_alfred_archive(error: Exception) -> bool:
    return "does not exist in ALFRED" in str(error)


def api_get_realtime_years(series_id: str, params: dict[str, Any], directory: Path) -> tuple[list[dict[str, Any]], bytes]:
    observations: list[dict[str, Any]] = []
    combined = bytearray()
    for year in range(2005, 2027):
        current = dict(params)
        current["realtime_start"] = "1776-07-04" if year == 2005 else f"{year}-01-01"
        current["realtime_end"] = f"{year}-12-31" if year < 2026 else "2026-12-11"
        try:
            rows, content = api_get_pages(series_id, current, directory / str(year))
        except RuntimeError as exc:
            if not (is_missing_alfred_archive(exc) or "No vintage dates exist for the specified real-time period" in str(exc)):
                raise
            manifest_record(
                source_id=series_id, track="pit", url_without_secret=f"{FRED_API}/series/observations",
                request_params={key: value for key, value in current.items() if key != "api_key"},
                retrieved_at_utc=utc_now(), provider="FRED/ALFRED", raw_path=None, sha256=None,
                row_count=0, status="failed", error=sanitize(exc),
                license_note="FRED public research data; source-specific terms apply",
                vintage_or_commit=next((part for part in directory.parts if part[:4].isdigit() and "T" in part), "unknown_snapshot"),
            )
            continue
        observations.extend(rows)
        combined.extend(content)
    return observations, bytes(combined)


def api_get_observation_years(series_id: str, params: dict[str, Any], directory: Path) -> tuple[list[dict[str, Any]], bytes]:
    observations: list[dict[str, Any]] = []
    combined = bytearray()
    for year in range(2005, 2027):
        current = dict(params)
        current["observation_start"] = f"{year}-01-01"
        current["observation_end"] = f"{year}-12-31" if year < 2026 else "2026-12-11"
        rows, content = api_get_pages(series_id, current, directory / str(year))
        observations.extend(rows)
        combined.extend(content)
    return observations, bytes(combined)


def download_pit_series(series_id: str, metadata: dict[str, Any], snapshot_id: str, output1_fallback: bool = False) -> dict[str, Any]:
    key = os.environ["FRED_API_KEY"]
    directory = ROOT / "data" / "raw" / "alfred_first" / snapshot_id / series_id
    client = PublicHttpClient(minimum_interval=0.75)
    meta_response = client.get(f"{FRED_API}/series", params={"series_id": series_id, "file_type": "json", "api_key": key})
    save_raw(directory / "metadata.json", meta_response.content)
    params = {
        "units": "lin", "observation_start": "2005-01-01", "observation_end": "2026-12-11",
        "realtime_start": "1776-07-04", "realtime_end": "2026-12-11",
        "output_type": 1 if output1_fallback else 4, "sort_order": "asc",
    }
    partitioned = False
    observation_partitioned = False
    if output1_fallback:
        try:
            observations, digest_input = api_get_pages(series_id, params, directory / "initial" / "full_realtime")
        except RuntimeError as exc:
            if "400" not in str(exc):
                raise
            if is_missing_alfred_archive(exc):
                raise ValueError(f"{series_id}: no ALFRED archive exists for the requested period") from exc
            if "vintage" not in str(exc).lower() or "limit" not in str(exc).lower():
                raise
            observation_partitioned = True
            observations, digest_input = api_get_observation_years(series_id, params, directory / "initial" / "by_observation_year")
    else:
        try:
            observations, digest_input = api_get_pages(series_id, params, directory / "initial")
        except RuntimeError as exc:
            if "400" not in str(exc):
                raise
            if is_missing_alfred_archive(exc):
                raise ValueError(f"{series_id}: no ALFRED archive exists for the requested period") from exc
            partitioned = True
            observations, digest_input = api_get_realtime_years(series_id, params, directory / "initial" / "by_year")
    if not observations:
        raise ValueError(f"{series_id}: no initial-release observations")
    verification: list[dict[str, Any]] = []
    for date in nearest_verification_dates(series_id):
        verify_params = {
            "units": "lin", "observation_start": date, "observation_end": date,
            "realtime_start": "1776-07-04", "realtime_end": "2026-12-11",
            "output_type": 1, "sort_order": "asc",
        }
        verify_partitioned = False
        try:
            rows, _ = api_get_pages(series_id, verify_params, directory / "verify" / date)
        except RuntimeError as exc:
            if "400" not in str(exc):
                raise
            verify_partitioned = True
            rows, _ = api_get_realtime_years(series_id, verify_params, directory / "verify" / date / "by_year")
        valid = [row for row in rows if row.get("value") not in {".", "", None}]
        first = min(valid, key=lambda row: row["realtime_start"]) if valid else None
        verification.append({"observation_date": date, "first_nonmissing": first, "row_count": len(rows), "realtime_partitioned_by_year": verify_partitioned})
    verification_path = directory / "verification.json"
    save_raw(verification_path, json.dumps(verification, indent=2).encode())
    initial = pd.DataFrame(observations)
    initial["value"] = initial["value"].replace({".": pd.NA, "": pd.NA})
    initial = initial.dropna(subset=["value"]).sort_values(["date", "realtime_start"]).drop_duplicates("date", keep="first")
    dates = initial["date"].tolist()
    record = {
        "source_id": series_id, "track": "pit", "url_without_secret": f"{FRED_API}/series/observations",
        "request_params": {**params, "realtime_partitioned_by_year_after_2000_vintage_limit": partitioned, "observation_partitioned_by_year_after_vintage_limit": observation_partitioned}, "retrieved_at_utc": utc_now(),
        "observation_start": min(dates), "observation_end": max(dates),
        "source_frequency": "daily" if metadata["role"] != "monthly_external_validation" else "monthly",
        "unit": metadata["unit"], "provider": "FRED/ALFRED initial release via output_type=1 full realtime fallback" if output1_fallback else "FRED/ALFRED initial release",
        "raw_path": str((directory / "initial").relative_to(ROOT)),
        "verification_path": str(verification_path.relative_to(ROOT)),
        "metadata_path": str((directory / "metadata.json").relative_to(ROOT)),
        "sha256": sha256_bytes(digest_input), "row_count": len(observations), "status": "success", "error": None,
        "license_note": "FRED/ALFRED public research data; source-specific terms apply",
        "vintage_or_commit": snapshot_id,
    }
    manifest_record(**record)
    return record


def download_external(snapshot_id: str) -> None:
    external = ROOT / "data" / "raw" / "external"
    external.mkdir(parents=True, exist_ok=True)
    repository = external / "oilsupplynews_repo"
    if not repository.exists():
        result = subprocess.run(
            ["git", "clone", "--depth", "1", "https://github.com/dkaenzig/oilsupplynews.git", str(repository)],
            capture_output=True, text=True, timeout=180,
        )
        if result.returncode:
            manifest_record(source_id="KANZIG", track="proxy", retrieved_at_utc=utc_now(), status="failed", error=sanitize(result.stderr), url_without_secret="https://github.com/dkaenzig/oilsupplynews", raw_path=None, sha256=None, row_count=0, request_params={"depth": 1}, provider="GitHub", license_note="CC BY 4.0", vintage_or_commit=None)
            return
    commit = subprocess.check_output(["git", "-C", str(repository), "rev-parse", "HEAD"], text=True).strip()
    source = repository / "oilSupplyNewsShocks_2025M12.xlsx"
    if not source.exists():
        matches = list(repository.rglob("oilSupplyNewsShocks_2025M12.xlsx"))
        source = matches[0] if matches else source
    manifest_record(
        source_id="KANZIG", track="proxy", url_without_secret="https://github.com/dkaenzig/oilsupplynews",
        request_params={"file": "oilSupplyNewsShocks_2025M12.xlsx"}, retrieved_at_utc=utc_now(),
        provider="Känzig Oil Supply News", raw_path=str(source.relative_to(ROOT)) if source.exists() else None,
        sha256=sha256_file(source) if source.exists() else None, row_count=None,
        status="success" if source.exists() else "failed", error=None if source.exists() else "Required 2025M12 vintage missing",
        license_note="CC BY 4.0", vintage_or_commit=commit,
    )
    client = PublicHttpClient()
    for source_id, url in {
        "EIA_WEEKLY_PAGE": "https://www.eia.gov/dnav/pet/PET_STOC_WSTK_A_EPC0_SAX_MBBL_W.htm",
        "ISHARES_TLT_PAGE": "https://www.ishares.com/us/products/239454/ishares-20-year-treasury-bond-etf",
        "SSGA_SPY_PAGE": "https://www.ssga.com/us/en/intermediary/etfs/spdr-sp-500-etf-trust-spy",
    }.items():
        try:
            response = client.get(url)
            path = external / snapshot_id / f"{source_id}.html"
            digest = save_raw(path, response.content)
            manifest_record(source_id=source_id, track="proxy", url_without_secret=url, request_params={}, retrieved_at_utc=utc_now(), provider=source_id, raw_path=str(path.relative_to(ROOT)), sha256=digest, row_count=None, status="success", error=None, license_note="Public issuer/provider page; terms apply", vintage_or_commit=snapshot_id)
        except Exception as exc:
            manifest_record(source_id=source_id, track="proxy", url_without_secret=url, request_params={}, retrieved_at_utc=utc_now(), provider=source_id, raw_path=None, sha256=None, row_count=None, status="failed", error=sanitize(exc), license_note="Public issuer/provider page; terms apply", vintage_or_commit=snapshot_id)


def download_track(track: str, refresh: bool = False, output1_fallback: bool = False) -> None:
    registry = load_config("series")["fred"]
    snapshot_id = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    records = {} if refresh else previous_successes("proxy" if track == "pit" else track)
    if track == "pit" and not refresh:
        monthly = {name for name, metadata in registry.items() if metadata["role"] == "monthly_external_validation"}
        records = {name: record for name, record in records.items() if name in monthly or record.get("track") == "both"}
        records.update(previous_successes("pit"))
    required: set[str] = set(registry) | {"SPY", "TLT"}
    client = PublicHttpClient()
    if track == "proxy":
        for series_id, metadata in registry.items():
            if not refresh and series_id in records and (ROOT / records[series_id]["raw_path"]).exists():
                continue
            try:
                records[series_id] = download_fred_snapshot(series_id, metadata, snapshot_id, client)
            except Exception as exc:
                manifest_record(source_id=series_id, track=track, url_without_secret=FRED_GRAPH, request_params={"id": series_id}, retrieved_at_utc=utc_now(), provider="FRED", raw_path=None, sha256=None, row_count=0, status="failed", error=sanitize(exc), license_note="FRED terms apply", vintage_or_commit=snapshot_id)
    else:
        for series_id, metadata in registry.items():
            if metadata["role"] == "monthly_external_validation":
                continue
            existing_output_type = records.get(series_id, {}).get("request_params", {}).get("output_type")
            output1_complete = series_id in records and existing_output_type == 1 and not records[series_id].get("request_params", {}).get("realtime_partitioned_by_year_after_2000_vintage_limit", True)
            if not refresh and series_id in records and records[series_id].get("track") == "pit" and (not output1_fallback or output1_complete):
                continue
            try:
                records[series_id] = download_pit_series(series_id, metadata, snapshot_id, output1_fallback=output1_fallback)
            except Exception as exc:
                manifest_record(source_id=series_id, track=track, url_without_secret=FRED_API, request_params={"series_id": series_id, "output_type": 4}, retrieved_at_utc=utc_now(), provider="FRED/ALFRED", raw_path=None, sha256=None, row_count=0, status="failed", error=sanitize(exc), license_note="FRED terms apply", vintage_or_commit=snapshot_id)
    write_active(track, records)
    for ticker in ["SPY", "TLT"]:
        if ticker in records and (ROOT / records[ticker]["raw_path"]).exists():
            continue
        try:
            records[ticker] = yahoo_download(ticker, snapshot_id)
        except Exception as exc:
            manifest_record(source_id=ticker, track=track, url_without_secret=f"https://finance.yahoo.com/quote/{ticker}/history/", request_params={}, retrieved_at_utc=utc_now(), provider="Yahoo Finance", raw_path=None, sha256=None, row_count=0, status="failed", error=sanitize(exc), license_note="Yahoo terms apply", vintage_or_commit=snapshot_id)
    write_active(track, records)
    if track == "proxy":
        download_external(snapshot_id)
    missing = sorted(required - set(records)) if track == "proxy" else sorted((set(registry) - {"INDPRO", "CPIAUCSL"} | {"SPY", "TLT"}) - set(records))
    if missing:
        raise RuntimeError(f"Required downloads failed: {missing}")
