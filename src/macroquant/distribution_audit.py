from __future__ import annotations

import html
import json
import re
from pathlib import Path

import pandas as pd

from .download import ROOT, active_manifest, atomic_json, sha256_file


def ishares_distributions(path: Path) -> pd.DataFrame:
    text = html.unescape(path.read_text())
    values = {}
    for key in ["exDate", "totalDistribution", "shortTermCapitalGain", "longTermCapitalGain"]:
        match = re.search(rf'"{key}":\{{"name":"{key}".*?"value":(\[.*?\])', text, re.DOTALL)
        if not match:
            raise ValueError(f"Missing issuer field {key}")
        values[key] = json.loads(match.group(1))
    lengths = {len(value) for value in values.values()}
    if len(lengths) != 1:
        raise ValueError(f"Inconsistent issuer distribution fields: {lengths}")
    frame = pd.DataFrame(values)
    for column in ["totalDistribution", "shortTermCapitalGain", "longTermCapitalGain"]:
        frame[column] = pd.to_numeric(frame[column], errors="raise")
    frame["date"] = pd.to_datetime(frame.pop("exDate").astype(str), format="%Y%m%d")
    return frame


def reconcile_ishares(path: Path, yahoo: pd.DataFrame) -> tuple[pd.DataFrame, dict[str, object]]:
    issuer = ishares_distributions(path).set_index("date")
    distributions = yahoo["Dividends"].fillna(0) + yahoo.get("Capital Gains", 0)
    observed = distributions[distributions != 0].rename("yahoo_distribution").to_frame()
    in_range = issuer[(issuer.index >= yahoo.index.min()) & (issuer.index <= yahoo.index.max())]
    joined = in_range.join(observed, how="outer")
    joined["difference"] = joined["yahoo_distribution"] - joined["totalDistribution"]
    joined["status"] = "MATCH"
    joined.loc[joined["totalDistribution"].isna(), "status"] = "YAHOO_NOT_ON_ISSUER_PAGE"
    joined.loc[joined["yahoo_distribution"].isna(), "status"] = "ISSUER_NOT_IN_YAHOO"
    both = joined["totalDistribution"].notna() & joined["yahoo_distribution"].notna()
    joined.loc[both & (joined["difference"].abs() > 0.005), "status"] = "MISMATCH_OVER_0_005_USD"
    joined.index.name = "date"
    joined = joined.reset_index()
    matched = joined["status"] == "MATCH"
    summary = {
        "provider": "iShares", "raw_page": str(path.relative_to(ROOT)),
        "issuer_first_ex_date": str(issuer.index.min().date()), "issuer_last_ex_date": str(issuer.index.max().date()),
        "issuer_rows": len(issuer), "yahoo_distribution_rows": len(observed), "matched_rows": int(matched.sum()),
        "yahoo_coverage_within_issuer_history": float(matched.sum() / len(observed)) if len(observed) else None,
        "tolerance_usd_per_share": 0.005,
        "unresolved_rows": int((~matched).sum()), "status": "PASS" if matched.all() else "REVIEW_REQUIRED",
    }
    return joined, summary


def tlt_distribution_corrections() -> pd.DataFrame:
    path = ROOT / "data" / "manifests" / "tlt_distribution_corrections.csv"
    if not path.exists():
        return pd.DataFrame(columns=["ticker", "ex_date", "distribution", "source_raw_path", "source_sha256", "reason"])
    corrections = pd.read_csv(path)
    corrections["ex_date"] = pd.to_datetime(corrections["ex_date"])
    for row in corrections.itertuples():
        if row.ticker != "TLT" or sha256_file(ROOT / row.source_raw_path) != row.source_sha256:
            raise ValueError(f"Invalid issuer evidence for distribution correction: {row.ex_date}")
    return corrections


def apply_tlt_distribution_corrections(yahoo: pd.DataFrame) -> pd.DataFrame:
    result = yahoo.copy()
    for row in tlt_distribution_corrections().itertuples():
        date = row.ex_date.tz_localize(result.index.tz) if result.index.tz is not None else row.ex_date
        if date not in result.index:
            raise ValueError(f"Distribution correction has no Yahoo session: {date}")
        current = float(result.at[date, "Dividends"]) + float(result.at[date, "Capital Gains"]) if "Capital Gains" in result else float(result.at[date, "Dividends"])
        if current == row.distribution:
            continue
        if current != 0:
            raise ValueError(f"Refusing to overwrite nonzero Yahoo distribution on {date}: {current}")
        result.at[date, "Dividends"] = row.distribution
    return result


def run_distribution_audit(yahoo: dict[str, pd.DataFrame], output: Path) -> dict[str, object]:
    from .quality import read_yahoo
    manifest = active_manifest("proxy")
    page = ROOT / manifest["ISHARES_TLT_PAGE"]["raw_path"]
    raw_tlt = read_yahoo(manifest["TLT"], "TLT")
    raw_detail, raw_summary = reconcile_ishares(page, raw_tlt)
    raw_detail.to_csv(output / "tlt_issuer_distribution_reconciliation_raw.csv", index=False)
    corrections = tlt_distribution_corrections()
    corrections.to_csv(output / "tlt_distribution_adjustments.csv", index=False)
    detail, summary = reconcile_ishares(page, yahoo["tlt"])
    summary.update({
        "raw_unresolved_rows": raw_summary["unresolved_rows"],
        "explicit_issuer_corrections": len(corrections),
        "raw_immutable": True,
        "correction_evidence": "data/manifests/tlt_distribution_corrections.csv",
    })
    detail.to_csv(output / "tlt_issuer_distribution_reconciliation.csv", index=False)
    atomic_json(output / "distribution_audit.json", {"TLT": summary, "SPY": {"status": "PARTIAL", "issuer_page_saved": True, "historical_distribution_file": None, "coverage": "not verified from a complete issuer history"}})
    return summary
