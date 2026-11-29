#!/bin/bash
# Wait for the latest GitHub Actions run, download the merged results, open the dashboard.
set -e
cd "$(dirname "$0")"
REPO=$(gh repo view --json nameWithOwner -q .nameWithOwner)
RUN_ID=$(gh run list -R "$REPO" -w benchmark.yml -L 1 --json databaseId -q '.[0].databaseId')
echo "==> run $RUN_ID (waits here until it is finished)"
gh run watch "$RUN_ID" -R "$REPO" --interval 60 --exit-status || true
rm -rf results && mkdir -p results
gh run download "$RUN_ID" -R "$REPO" -n benchmark-results -D results
echo "==> results in $(pwd)/results"
open results/dashboard.html
