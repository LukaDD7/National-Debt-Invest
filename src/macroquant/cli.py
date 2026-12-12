from __future__ import annotations

import argparse
import os
import sys
from pathlib import Path


def set_thread_limits() -> None:
    for name in ["OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"]:
        os.environ[name] = "1"


def main() -> int:
    parser = argparse.ArgumentParser(prog="macroquant")
    parser.add_argument("--config", default="config/base.yaml")
    subparsers = parser.add_subparsers(dest="command", required=True)
    for command in ["download", "audit", "prepare", "run"]:
        sub = subparsers.add_parser(command)
        sub.add_argument("--track", choices=["proxy", "pit", "proxy_lag1", "proxy_lag10"], required=True)
        if command == "download":
            sub.add_argument("--refresh", action="store_true")
            sub.add_argument("--output1-fallback", action="store_true")
    subparsers.add_parser("report")
    args = parser.parse_args()
    set_thread_limits()
    if Path(args.config).resolve() != Path("config/base.yaml").resolve():
        raise ValueError("The research contract permits only config/base.yaml")
    if args.command == "download":
        from .download import download_track
        if args.track not in {"proxy", "pit"}:
            raise ValueError("Lag sensitivity tracks reuse the Track A download")
        download_track(args.track, refresh=args.refresh, output1_fallback=args.output1_fallback)
    elif args.command == "prepare":
        from .pipeline import prepare_track
        outputs = prepare_track(args.track)
        for name, path in outputs.items():
            print(f"{name}: {path}")
    elif args.command == "audit":
        from .pipeline import audit_track
        result = audit_track(args.track)
        if args.track == "pit":
            from .audit import write_alfred_verification_audit
            verification = write_alfred_verification_audit()
            if verification["mismatch_count"]:
                raise RuntimeError(f"ALFRED initial-release verification failed: {verification['mismatch_count']} checks")
        print(result.groupby("series").size().to_string())
    elif args.command == "run":
        from .walkforward import run_experiments
        run_id = run_experiments(args.track)
        print(f"RUN_ID={run_id}")
    elif args.command == "report":
        from .report import generate_all_reports
        generate_all_reports()
    return 0


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except Exception as exc:
        print(f"ERROR: {type(exc).__name__}: {exc}", file=sys.stderr)
        raise
