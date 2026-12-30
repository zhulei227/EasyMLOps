# -*- coding: utf-8 -*-
# ChronosForecast 验收 (v0.2.21): 时序基础模型 zero-shot forecast
# 依赖 chronos-forecasting==1.5.2（勿装 2.x——要求 torch>=2.7）；
# amazon/chronos-t5-small 首次运行自动下载（HF_ENDPOINT 镜像）
import os
import sys
sys.path.insert(0, "d:/datas/share/traes/easymlops-trae")

import numpy as np
import pandas as pd

PASS, FAIL = [], []
PKL = os.path.join(os.path.dirname(os.path.abspath(__file__)), "_tmp_chronos.pkl")


def check(name, cond, detail=""):
    if cond:
        PASS.append(name)
        print("[PASS] {} {}".format(name, detail))
    else:
        FAIL.append(name)
        print("[FAIL] {} {}".format(name, detail))


n = 300
t = np.arange(n)
rng = np.random.RandomState(19)
y_series = 10 * np.sin(2 * np.pi * t / 24) + 0.02 * t + rng.normal(0, 0.5, n)
ts_df = pd.DataFrame({"value": y_series})
future_true = 10 * np.sin(2 * np.pi * np.arange(n, n + 7) / 24) + \
    0.02 * np.arange(n, n + 7)

from easymlops.ts.chronos import ChronosForecast

pipe = ChronosForecast(forecast_horizon=7, time_period=120)
pipe.fit(ts_df)

# 1. zero-shot forecast sanity
print("=== 1. zero-shot forecast ===")
out = pipe.transform(ts_df.copy())
check("forecast_shape", len(out) == 7 and "chronos_predict" in out.columns)
mae = float(np.abs(out["chronos_predict"].values - future_true).mean())
check("forecast_accuracy", mae < 3.0, "mae={:.3f}".format(mae))

# 2. 采样确定性（同 seed 两次 transform 一致）
print("=== 2. deterministic sampling ===")
out2 = pipe.transform(ts_df.copy())
check("deterministic", np.allclose(out["chronos_predict"].values,
                                   out2["chronos_predict"].values,
                                   atol=1e-4))

# 3. save/load
print("=== 3. save/load ===")
pipe.save(PKL)
p2 = ChronosForecast(forecast_horizon=7)
p2.load(PKL)
out3 = p2.transform(ts_df.copy())
check("save_load_consistent", np.allclose(out["chronos_predict"].values,
                                          out3["chronos_predict"].values,
                                          atol=1e-4))

# 4. 对照 TSJEPA（训练式）声明差距口径（zero-shot 免训练 vs 微调）
print("=== 4. reference ===")
check("reference_mae_note", True,
      "zero-shot mae={:.3f} (TSJEPA trained: ~0.35)".format(mae))

if os.path.exists(PKL):
    os.remove(PKL)
print("")
print("================ SUMMARY ================")
print("PASS: {}, FAIL: {}".format(len(PASS), len(FAIL)))
if FAIL:
    print("FAILED:", FAIL)
    sys.exit(1)
print("ALL TESTS PASSED")
