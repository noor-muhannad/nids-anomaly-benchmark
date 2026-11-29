"""
Settings for the NIDS anomaly-detection benchmark (part 2 of the list).
"""
import os
from pathlib import Path

ROOT = Path(__file__).resolve().parent
WORK = ROOT / "work"                      # pcap, windows, raw flows (not committed)
FEATURES = ROOT / "features"              # labelled feature tables (parquet)
RESULTS_CSV = ROOT / "results" / "results.csv"
DASHBOARD_HTML = ROOT / "results" / "dashboard.html"

# ---------------------------------------------------------------- data
# CIC-IDS2017, Friday 7 July 2017 (Botnet ARES, PortScan, DDoS LOIT).
# Official source (needs the CIC registration form): https://www.unb.ca/cic/datasets/ids-2017.html
# Default download = public Hugging Face mirror of the original CIC files.
PCAP_URL = os.environ.get(
    "PCAP_URL",
    "https://huggingface.co/datasets/bencorn/CICIDS2017/resolve/main/pcaps/Friday-WorkingHours.pcap",
)

# Time windows cut from the day (UTC; CIC times are local Canadian time, UTC-3).
# Windows only decide WHICH traffic is processed. Labels are assigned by IP
# addresses (below), so a wrong time offset changes the mix, never the labels.
WINDOWS = {
    "W1_benign":   ("2017-07-07 12:30:00", "2017-07-07 12:50:00"),   # 09:30-09:50 local
    "W2_bot":      ("2017-07-07 13:00:00", "2017-07-07 13:40:00"),   # 10:00-10:40, Botnet ARES
    "W3_portscan": ("2017-07-07 17:50:00", "2017-07-07 18:10:00"),   # 14:50-15:10, PortScan
    "W4_ddos":     ("2017-07-07 18:55:00", "2017-07-07 19:05:00"),   # 15:55-16:05, DDoS LOIT
}

# Ground truth from the CIC-IDS2017 attack description (unb.ca):
BOT_CNC = "205.174.165.73"
BOT_VICTIMS = {"192.168.10.15", "192.168.10.9", "192.168.10.14", "192.168.10.5", "192.168.10.8"}
FW_NAT = "172.16.0.1"           # attacker traffic appears behind the firewall NAT
WEB_VICTIM = "192.168.10.50"
NAT_ATTACK_LABEL = {"W3_portscan": "PortScan", "W4_ddos": "DDoS"}   # windows where FW_NAT<->WEB_VICTIM = attack

# ---------------------------------------------------------------- splits
SEED = 42
N_TRAIN_BENIGN = 20000        # models are fitted on benign traffic only
N_VAL_BENIGN = 5000           # benign hold-out that sets the alarm threshold
N_TEST_BENIGN = 10000
N_TEST_ATTACK = 10000         # shared equally between attack types (as far as available)
THRESHOLD_PERCENTILE = 95.0   # alarm if score > 95th percentile of benign validation scores
KDE_TRAIN_CAP = 5000          # kernel / kNN estimators are fitted on at most this many rows

# ---------------------------------------------------------------- run
TIME_LIMIT_SEC = int(os.environ.get("TIME_LIMIT_SEC", 900))
DEEP_EPOCHS = 30
