"""
Raw CICFlowMeter CSVs + Zeek conn.log (JSON) -> labelled feature tables.

    python build_features.py           -> features/cicflowmeter.parquet, features/zeek.parquet, features/summary.json

Labels (ground truth from the CIC-IDS2017 description):
  * Bot      : flow between the ARES C&C 205.174.165.73 and one of the 5 victim PCs
  * PortScan : flow between the firewall NAT 172.16.0.1 and 192.168.10.50 inside the PortScan window
  * DDoS     : the same pair inside the DDoS window
  * everything else = Benign
"""
import glob
import json
import os

import numpy as np
import pandas as pd

import config


def label(src, dst, window):
    src, dst = src.astype(str), dst.astype(str)
    pair = lambda a, b: ((src == a) & (dst == b)) | ((src == b) & (dst == a))
    bot = ((src == config.BOT_CNC) & dst.isin(config.BOT_VICTIMS)) | \
          ((dst == config.BOT_CNC) & src.isin(config.BOT_VICTIMS))
    nat = pair(config.FW_NAT, config.WEB_VICTIM)
    out = np.full(len(src), "Benign", dtype=object)
    out[bot.values] = "Bot"
    for w, name in config.NAT_ATTACK_LABEL.items():
        out[(nat & (window == w)).values] = name
    return out


# ------------------------------------------------------------------ CICFlowMeter
CIC_DROP = {"src_ip", "dst_ip", "src_port", "dst_port", "timestamp", "src_mac", "dst_mac"}


def load_cic(raw):
    frames = []
    for f in sorted(glob.glob(os.path.join(raw, "*.csv"))):
        try:
            df = pd.read_csv(f, low_memory=False)
        except pd.errors.EmptyDataError:
            continue
        if df.empty:
            continue
        df["window"] = os.path.basename(f).split("__")[0]
        frames.append(df)
    df = pd.concat(frames, ignore_index=True)
    df["attack_type"] = label(df["src_ip"], df["dst_ip"], df["window"])
    feats = [c for c in df.columns if c not in CIC_DROP | {"window", "attack_type"}]
    X = df[feats].apply(pd.to_numeric, errors="coerce")
    return X, df[["window", "attack_type"]]


# ------------------------------------------------------------------ Zeek
ZEEK_NUM = ["duration", "orig_bytes", "resp_bytes", "missed_bytes",
            "orig_pkts", "orig_ip_bytes", "resp_pkts", "resp_ip_bytes"]
ZEEK_STATES = ["S0", "S1", "SF", "REJ", "S2", "S3", "RSTO", "RSTR", "RSTOS0", "RSTRH", "SH", "SHR", "OTH"]


def load_zeek(raw):
    frames = []
    for d in sorted(glob.glob(os.path.join(raw, "*"))):
        f = os.path.join(d, "conn.log")
        if not os.path.exists(f):
            continue
        df = pd.read_json(f, lines=True)
        df["window"] = os.path.basename(d)
        # Zeek's write order (and uids) can differ between runs; fix a deterministic row order
        # so the seeded train/test sampling picks the same flows every run.
        key = [c for c in ["ts", "id.orig_h", "id.orig_p", "id.resp_h", "id.resp_p", "proto",
                           "duration", "orig_bytes", "resp_bytes", "orig_pkts", "resp_pkts",
                           "conn_state", "history"] if c in df]
        df = df.sort_values(key, kind="mergesort", na_position="first").reset_index(drop=True)
        frames.append(df)
    df = pd.concat(frames, ignore_index=True)
    df["attack_type"] = label(df["id.orig_h"], df["id.resp_h"], df["window"])
    X = pd.DataFrame({c: pd.to_numeric(df.get(c, 0), errors="coerce") for c in ZEEK_NUM})
    for p in ["tcp", "udp", "icmp"]:
        X[f"proto_{p}"] = (df["proto"] == p).astype(float)
    for s in ZEEK_STATES:
        X[f"state_{s}"] = (df["conn_state"].fillna("") == s).astype(float)
    X["history_len"] = df["history"].fillna("").astype(str).str.len() if "history" in df else 0.0
    return X, df[["window", "attack_type"]]


def main():
    config.FEATURES.mkdir(parents=True, exist_ok=True)
    summary = {}
    for name, loader, raw in [("cicflowmeter", load_cic, config.WORK / "cic"),
                              ("zeek", load_zeek, config.WORK / "zeek")]:
        X, meta = loader(str(raw))
        X = X.replace([np.inf, -np.inf], np.nan).fillna(0.0).astype("float32")
        out = pd.concat([X, meta.reset_index(drop=True)], axis=1)
        out.to_parquet(config.FEATURES / f"{name}.parquet", index=False)
        tab = meta.groupby(["window", "attack_type"]).size().unstack(fill_value=0)
        summary[name] = {"rows": int(len(out)), "features": int(X.shape[1]),
                         "by_window": json.loads(tab.to_json(orient="index")),
                         "by_type": meta.attack_type.value_counts().to_dict()}
        print(f"\n== {name}: {len(out):,} flows, {X.shape[1]} features")
        print(tab.to_string())
    (config.FEATURES / "summary.json").write_text(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
