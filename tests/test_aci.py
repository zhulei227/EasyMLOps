# -*- coding: utf-8 -*-
# AdaptiveConformalForecast (ACI) 验收 (v0.2.21): 时序自适应保形区间
# 依赖: 包装任意 forecast pipe(测试用 ChronosForecast, amazon/chronos-t5-small
# 首次自动下载, HF_ENDPOINT 镜像)
import os
import sys
sys.path.insert(0, "d:/datas/share/traes/easymlops-trae")

import numpy as np
import pandas as pd

PASS, FAIL = [], []
PKL = "d:/datas/share/traes/easymlops-trae/tests/_tmp_aci.pkl"


def check(name, cond, detail=""):
    if cond:
        PASS.append(name)
        print("[PASS] {} {}".format(name, detail))
    else:
        FAIL.append(name)
        print("[FAIL] {} {}".format(name, detail))


n = 500
t = np.arange(n)
rng = np.random.RandomState(19)
y_series = 10 * np.sin(2 * np.pi * t / 24) + 0.02 * t + rng.normal(0, 0.5, n)
y_series[350:] *= 1.8        # 漂移段: 幅值放大
ts_df = pd.DataFrame({"value": y_series})

from easymlops.ts.chronos import ChronosForecast
from easymlops.ts.aci import AdaptiveConformalForecast

fp = ChronosForecast(forecast_horizon=7, time_period=120)
fp.fit(ts_df[:200])

# ============ 1. 校准（滚窗残差 → 初始 q） ============
print("=== 1. calibrate ===")
aci = AdaptiveConformalForecast(alpha=0.1, gamma=0.05, forecast_horizon=7)
aci.fit(ts_df[:200], pipe=fp)
check("initial_q_positive", aci.q_t is not None and aci.q_t > 0,
      "q={:.3f}".format(aci.q_t))
check("residuals_collected", len(aci.residuals_) > 0,
      "n={}".format(len(aci.residuals_)))

# ============ 2. 区间输出 ============
print("=== 2. interval ===")
low, up = aci.interval(10.0)
check("interval_bracket", low < 10.0 < up and
      np.isclose(up - 10.0, aci.q_t), "[{:.2f}, {:.2f}]".format(low, up))

# ============ 3. 漂移段在线自适应（err 反馈 → q 变宽） ============
print("=== 3. drift adaptation ===")
q_before = aci.q_t
pred = fp.transform(ts_df.iloc[:360].copy())["chronos_predict"].values[:7]
true = y_series[360:367]
aci.update(pred, true)
check("alpha_adapts_down", aci.alpha_t < 0.1,
      "alpha_t={:.4f}".format(aci.alpha_t))
check("q_widens_on_drift", aci.q_t > q_before,
      "q {:.3f} -> {:.3f}".format(q_before, aci.q_t))

# ============ 4. coverage 报告 ============
print("=== 4. coverage report ===")
rep = aci.coverage_report()
check("coverage_report_fields",
      all(k in rep for k in ("empirical_coverage", "target_coverage",
                             "alpha_t", "q_t", "steps")), str(rep)[:80])

# ============ 5. save/load（在线状态持久化） ============
print("=== 5. save/load ===")
aci.save(PKL)
p2 = AdaptiveConformalForecast()
p2.load(PKL)
check("save_load_state",
      p2.q_t == aci.q_t and p2.alpha_t == aci.alpha_t and
      len(p2.residuals_) == len(aci.residuals_))

if os.path.exists(PKL):
    os.remove(PKL)
print("")
print("================ SUMMARY ================")
print("PASS: {}, FAIL: {}".format(len(PASS), len(FAIL)))
if FAIL:
    print("FAILED:", FAIL)
    sys.exit(1)
print("ALL TESTS PASSED")
