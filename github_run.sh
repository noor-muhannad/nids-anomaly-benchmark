#!/bin/bash
# Upload the project to GitHub and start the benchmark on GitHub Actions.
#   bash github_run.sh                 # normal run (900 s per model)
#   bash github_run.sh 600             # custom time limit per model, in seconds
#   bash github_run.sh 900 <pcap-url>  # another PCAP
set -e
cd "$(dirname "$0")"
TIME_LIMIT="${1:-900}"
PCAP_URL="${2:-https://huggingface.co/datasets/bencorn/CICIDS2017/resolve/main/pcaps/Friday-WorkingHours.pcap}"
REPO_NAME="nids-anomaly-benchmark"

command -v gh >/dev/null || { echo "==> installing GitHub CLI"; brew install gh; }

if ! gh auth status >/dev/null 2>&1; then
  echo "==> log in to GitHub (a browser window opens)"
  gh auth login -h github.com -p https -w -s workflow
else
  if ! gh auth status 2>&1 | grep -q "workflow"; then
    echo "==> GitHub needs the workflow permission: copy the code shown, press Enter, paste it in the browser"
    gh auth refresh -h github.com -s workflow
  fi
fi
gh auth setup-git
LOGIN=$(gh api user -q .login)

[ -d .git ] || git init -q -b main
git config user.name  >/dev/null || git config user.name  "$LOGIN"
git config user.email >/dev/null || git config user.email "$LOGIN@users.noreply.github.com"
git add -A
git commit -qm "NIDS anomaly benchmark" || true

if ! git remote get-url origin >/dev/null 2>&1; then
  echo "==> creating public repo $LOGIN/$REPO_NAME"
  gh repo create "$REPO_NAME" --public --source=. --remote=origin --push
else
  git push -q -u origin main
fi

echo "==> starting the benchmark (time limit ${TIME_LIMIT}s per run)"
for i in 1 2 3 4 5 6; do
  gh workflow run benchmark.yml -R "$LOGIN/$REPO_NAME" -f time_limit="$TIME_LIMIT" -f pcap_url="$PCAP_URL" && break
  sleep 10        # GitHub needs a few seconds to register a new workflow
done

URL="https://github.com/$LOGIN/$REPO_NAME/actions"
echo ""
echo "Started. Progress: $URL"
echo "When it finishes:  bash github_results.sh"
open "$URL"
