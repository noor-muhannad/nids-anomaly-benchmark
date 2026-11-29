"""
Merge the per-shard results produced by GitHub Actions into one results.csv
and build the dashboard.

    python merge_results.py shards/      # folder containing results-shard-*/ sub-folders
"""
import shutil
import sys
from pathlib import Path

import pandas as pd

import config


def main(src):
    src = Path(src)
    csvs = sorted(src.glob("**/results.csv"))
    if not csvs:
        sys.exit(f"no results.csv found under {src}")
    df = pd.concat([pd.read_csv(p) for p in csvs], ignore_index=True)
    df = df.drop_duplicates(subset=["source", "model"], keep="last")
    df = df.sort_values(["source", "model"])
    config.RESULTS_CSV.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(config.RESULTS_CSV, index=False)
    cat = next(src.glob("**/catalog.json"))
    shutil.copy(cat, config.RESULTS_CSV.parent / "catalog.json")
    print(f"merged {len(csvs)} shards -> {len(df)} runs")
    print(df.status.value_counts().to_string())

    import make_dashboard
    make_dashboard.main()


if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else "shards")
