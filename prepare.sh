#!/bin/bash
# PCAP -> CICFlowMeter + Zeek flows (runs on the GitHub Actions runner).
#   needs: editcap (tshark), libpcap, docker (zeek/zeek image), python cicflowmeter==0.4.1
set -euo pipefail
cd "$(dirname "$0")"
WORK=work
mkdir -p $WORK/windows $WORK/chunks $WORK/cic $WORK/zeek

PCAP_URL=$(python -c "import config; print(config.PCAP_URL)")
if [ ! -s $WORK/day.pcap ]; then
  echo "==> downloading $PCAP_URL"
  curl -L --fail --retry 5 --retry-delay 10 -o $WORK/day.pcap "$PCAP_URL"
fi
capinfos -c -a -e $WORK/day.pcap || true

# ---- cut the time windows
python - <<'EOF' > $WORK/windows.txt
import config
for k, (a, b) in config.WINDOWS.items():
    print(k, a.replace(" ", "T"), b.replace(" ", "T"))
EOF
while read -r name start stop; do
  echo "==> window $name  $start .. $stop (UTC)"
  TZ=UTC editcap -A "${start/T/ }" -B "${stop/T/ }" $WORK/day.pcap $WORK/windows/$name.pcap
  capinfos -c $WORK/windows/$name.pcap | tail -1
done < $WORK/windows.txt
rm -f $WORK/day.pcap          # free 8 GB

# ---- Zeek (official docker image), JSON conn.log per window
for f in $WORK/windows/*.pcap; do
  name=$(basename "$f" .pcap)
  mkdir -p $WORK/zeek/$name
  docker run --rm -v "$PWD/$WORK":/w -w /w/zeek/$name zeek/zeek:latest \
    zeek -C -r /w/windows/$name.pcap LogAscii::use_json=T
  sudo chown -R "$(id -u)":"$(id -g)" $WORK/zeek/$name || true
  echo "   zeek $name: $(wc -l < $WORK/zeek/$name/conn.log) connections"
done

# ---- CICFlowMeter: split each window into chunks and run them in parallel
for f in $WORK/windows/*.pcap; do
  name=$(basename "$f" .pcap)
  editcap -c 250000 "$f" $WORK/chunks/${name}__.pcap
done
ls $WORK/chunks | wc -l
ls $WORK/chunks/*.pcap | xargs -P "$(nproc)" -I{} sh -c \
  'out=work/cic/$(basename {} .pcap).csv; cicflowmeter -f {} -c "$out" >/dev/null 2>&1 || echo "cicflowmeter failed on {}"; echo "   cic $(basename {}): $(wc -l < "$out" 2>/dev/null || echo 0) flows"'
echo "==> done"
