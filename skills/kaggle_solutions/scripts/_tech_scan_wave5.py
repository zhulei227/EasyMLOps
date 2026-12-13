# -*- coding: utf-8 -*-
"""第五波技术扫描: TS/编码/损失函数/统计检验等未实现族。
用法: python scripts/_tech_scan_wave5.py
"""
import re
from collections import Counter
from pathlib import Path

PAGES = Path(__file__).resolve().parent.parent / "data" / "pages"

TECHS = {
    "woe encoding": r"weight of evidence|woe",
    "catboost ordered encoding": r"catboost encod|ordered target stat",
    "james-stein/glmm encoding": r"james.?stein|glmm encod",
    "hashing encoding": r"hashing encod|feature hash",
    "rank/ordinal encoding": r"rank encod|ordinal encod",
    "quantile/huber loss": r"quantile loss|huber loss|pinball loss",
    "sample weights": r"sample weight",
    "interaction constraints": r"interaction constraint|monotone constraint",
    "dtw similarity": r"dynamic time warping|\bdtw\b",
    "change point detection": r"change.?point|cusum|ruptures",
    "stationarity tests": r"adf test|augmented dickey|kpss|stationarity test",
    "acf/pacf features": r"autocorrelation|\bpacf\b|\bacf\b",
    "granger causality": r"granger",
    "arima/exog features": r"\barima\b|sarimax",
    "prophet/calendar": r"prophet|holiday feature|calendar feature",
    "fourier/tsfresh": r"tsfresh|fourier transform",
    "spectrogram/wavelet": r"spectrogram|wavelet",
    "permutation importance": r"permutation importance",
    "shap values": r"\bshap\b",
    "nested cv": r"nested (cross|cv)",
    "oof stacking leak check": r"leakage|leaky|data leak",
    "early stopping tuning": r"early stopping",
    "prob calibration (sklearn)": r"calibrated classifier|isotonic regression|platt scaling",
    "column selector/feature set search": r"feature (set )?selection.{0,30}(search|greedy|hill)|greedy feature",
    "polynomial interactions (ts)": r"differencing|lag.{0,10}feature",
}


counts = Counter()
docs_with = Counter()
files = list(PAGES.rglob("*.txt"))
compiled = {k: re.compile(v, re.I) for k, v in TECHS.items()}
for f in files:
    try:
        text = f.read_text(encoding="utf-8", errors="ignore").lower()
    except Exception:
        continue
    for k, rx in compiled.items():
        n = len(rx.findall(text))
        if n:
            counts[k] += n
            docs_with[k] += 1

print("corpus: {} solution pages\n".format(len(files)))
print("{:<38}{:>9}{:>7}".format("technique(wave5)", "mentions", "docs"))
for k, v in counts.most_common():
    print("{:<38}{:>9}{:>7}".format(k, v, docs_with[k]))
for k in set(TECHS) - set(counts):
    print("{:<38}{:>9}{:>7}".format(k, 0, 0))
