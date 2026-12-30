# -*- coding: utf-8 -*-
# 第五波 pipe 验收 (v0.2.18): audit_leakage(泄漏审计) + WaveletFeaturePipe(小波特征)
import os
import sys
sys.path.insert(0, "d:/datas/share/traes/easymlops-trae")

import numpy as np
import pandas as pd

from easymlops.table.validation import audit_leakage

PASS, FAIL = [], []
PKL = os.path.join(os.path.dirname(os.path.abspath(__file__)), "_tmp_wave5.pkl")


def check(name, cond, detail=""):
    if cond:
        PASS.append(name)
        print("[PASS] {} {}".format(name, detail))
    else:
        FAIL.append(name)
        print("[FAIL] {} {}".format(name, detail))


rng = np.random.RandomState(7)

# ============ 1. audit_leakage ============
print("=== 1. audit_leakage ===")
n_l = 200
train_leak = pd.DataFrame({
    "f0": rng.normal(0, 1, n_l),
    "f1": rng.normal(0, 1, n_l),
    "leaky_col": rng.normal(0, 1, n_l),
    "ts": pd.date_range("2024-01-01", periods=n_l, freq="D"),
})
# leaky_col = y 的镜像 → 目标泄漏
y_l = pd.Series(rng.binomial(1, 0.5, n_l)).astype(float)
train_leak["leaky_col"] = y_l * 10 + rng.normal(0, 0.01, n_l)
test_leak = pd.DataFrame({
    "f0": rng.normal(3, 1, 50),          # 均值漂移 >30%
    "f1": rng.normal(0, 1, 50),
    "leaky_col": rng.normal(0, 1, 50),
    "ts": pd.date_range("2024-01-01", periods=50, freq="D"),   # 早于 train 结束? 不早于起点
})
# test 中混入 train 重复行
test_leak.iloc[0] = train_leak.iloc[0].values

report = audit_leakage(train_leak, y=y_l, test_df=test_leak, time_col="ts")
check("leak_target_detected", "leaky_col" in report["suspect_cols"],
      "suspect={}".format(report["suspect_cols"]))
check("leak_drift_detected", "f0" in report["drift_cols"],
      "drift={}".format(report["drift_cols"]))
check("leak_dup_detected", report["duplicate_rows"] >= 1,
      "dups={}".format(report["duplicate_rows"]))
check("leak_warnings_populated", len(report["warnings"]) >= 3,
      "n_warnings={}".format(len(report["warnings"])))
# 无泄漏干净数据 → 无告警
clean_tr = pd.DataFrame({"a": rng.normal(0, 1, 100), "b": rng.normal(0, 1, 100)})
clean_te = pd.DataFrame({"a": rng.normal(0, 1, 30), "b": rng.normal(0, 1, 30)})
y_c = pd.Series(rng.normal(0, 1, 100))
report_clean = audit_leakage(clean_tr, y=y_c, test_df=clean_te)
check("leak_clean_no_warning", len(report_clean["warnings"]) == 0,
      "warnings={}".format(report_clean["warnings"]))

# ============ 2. WaveletFeaturePipe ============
print("=== 2. WaveletFeaturePipe ===")
try:
    import pywt
    HAS_PYWT = True
except ImportError:
    HAS_PYWT = False

if HAS_PYWT:
    from easymlops.ts.features import WaveletFeaturePipe

    n_w = 120
    ts_df = pd.DataFrame({
        "group": ["g1"] * n_w,
        "time": list(range(n_w)),
        "value": np.sin(np.linspace(0, 20, n_w)) +
                 np.concatenate([np.zeros(60), np.full(60, 3.0)]) +   # 突变
                 rng.normal(0, 0.1, n_w),
    })
    wpipe = WaveletFeaturePipe(cols="value", window=32, levels=2)
    wpipe.fit(ts_df)
    wout = wpipe.transform(ts_df.copy())
    expected = {"value_wavelet32_approx", "value_wavelet32_detail_1",
                "value_wavelet32_detail_2"}
    check("wavelet_cols", expected.issubset(set(wout.columns)),
          "cols={}".format([c for c in wout.columns if "wavelet" in c][:4]))
    # 能量占比和 ≈ 1
    sums = (wout[list(expected)].iloc[40:].sum(axis=1))
    check("wavelet_ratios_sum_1", np.allclose(sums, 1.0, atol=1e-6),
          "mean_sum={:.6f}".format(float(sums.mean())))
    # 突变段 detail 能量升高(细节层捕捉阶跃突变; 平滑正弦能量在近似层)
    detail_before = float(wout["value_wavelet32_detail_1"].iloc[55:60].mean())
    detail_after = float(wout["value_wavelet32_detail_1"].iloc[75:80].mean())
    check("wavelet_detects_shift", detail_after > detail_before,
          "before={:.3f} after={:.3f}".format(detail_before, detail_after))
    # 单条窗口不足 → fill 语义(默认 0)
    s_w = wpipe.transform_single({"group": "g1", "time": 100, "value":
                                  float(ts_df["value"].iloc[100])})
    check("wavelet_single_fill_semantics",
          s_w["value_wavelet32_approx"] == 0.0,
          "approx={}".format(s_w["value_wavelet32_approx"]))
    # save/load
    wpipe.save(PKL)
    wpipe2 = WaveletFeaturePipe(cols="value")
    wpipe2.load(PKL)
    check("wavelet_save_load", wpipe2.wavelet == "db4" and wpipe2.levels == 2)
else:
    print("[SKIP] PyWavelets not installed")

if os.path.exists(PKL):
    os.remove(PKL)
print("")
print("================ SUMMARY ================")
print("PASS: {}, FAIL: {}".format(len(PASS), len(FAIL)))
if FAIL:
    print("FAILED:", FAIL)
    sys.exit(1)
print("ALL TESTS PASSED")
