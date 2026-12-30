# -*- coding: utf-8 -*-
# DriftMonitor 验收 (v0.2.21): 漂移监控闭环(对抗验证+列级漂移+质量门禁+tracker)
import os
import sys
sys.path.insert(0, "d:/datas/share/traes/easymlops-trae")

import numpy as np
import pandas as pd
from sklearn.datasets import make_classification, make_regression

PASS, FAIL = [], []
PKL = os.path.join(os.path.dirname(os.path.abspath(__file__)), "_tmp_drift.pkl")


def check(name, cond, detail=""):
    if cond:
        PASS.append(name)
        print("[PASS] {} {}".format(name, detail))
    else:
        FAIL.append(name)
        print("[FAIL] {} {}".format(name, detail))


rng = np.random.RandomState(9)
x_r, y_r = make_regression(n_samples=400, n_features=5, noise=10.0, random_state=9)
ref = pd.DataFrame(x_r, columns=["m{}".format(i) for i in range(5)])

# ============ 1. 同分布 → passed ============
print("=== 1. no drift ===")
from easymlops.core.monitor import DriftMonitor

monitor = DriftMonitor(reference_df=ref, random_state=9)
same = pd.DataFrame(rng.normal(0, 1, (200, 5)) * x_r.std(0) + x_r.mean(0),
                    columns=ref.columns)
r1 = monitor.check(same)
check("same_dist_passed", r1["passed"] and
      (r1["shift_auc"] is None or r1["shift_auc"] < 0.7),
      "shift_auc={}".format(r1["shift_auc"]))
check("same_dist_no_drift_cols", len(r1["drifted_cols"]) == 0)

# ============ 2. 平移漂移 → failed + 漂移列定位 ============
print("=== 2. shifted drift ===")
shifted = ref[:200].copy()
shifted["m1"] = shifted["m1"] + 3.0
shifted["m3"] = shifted["m3"] - 2.5
r2 = monitor.check(shifted)
check("shifted_failed", not r2["passed"],
      "shift_auc={}".format(r2["shift_auc"]))
check("shifted_drift_cols", set(r2["drifted_cols"]) == {"m1", "m3"},
      "cols={}".format(sorted(r2["drifted_cols"])))
check("shifted_warning", any("shift" in w or "drift" in w
                             for w in r2["warnings"]))

# ============ 3. tracker 联动 + 告警回调 ============
print("=== 3. tracker + alert ===")
from easymlops.core.tracker import Tracker

t = Tracker(mode="offline", experiment_name="drift-test",
            log_dir=os.path.join(os.path.dirname(os.path.abspath(__file__)), "_tmp_drift_logs"))
alerts = []
m2 = DriftMonitor(reference_df=ref, tracker=t,
                  alert_callback=lambda r: alerts.append(r), random_state=9)
m2.watch(shifted)
m2.watch(same)
t.summary()
check("tracker_logged", os.path.exists(
    os.path.join(os.path.dirname(os.path.abspath(__file__)), "_tmp_drift_logs")), )
check("alert_fired_once", len(alerts) == 1,
      "alerts={}".format(len(alerts)))
check("history_recorded", len(m2.history_) == 2)

# ============ 4. 质量门禁(分类 pipe + 标签) ============
print("=== 4. quality gate ===")
from easymlops.table.classification import LGBMClassification

x_c, y_c = make_classification(n_samples=400, n_features=5, n_informative=3,
                               random_state=9)
clf_df = pd.DataFrame(x_c, columns=["c{}".format(i) for i in range(5)])
y_c = pd.Series(y_c)
clf = LGBMClassification(y=y_c[:300], use_faster_predictor=False)
clf.fit(clf_df[:300])
m3 = DriftMonitor(reference_df=clf_df[:300], random_state=9)
r3 = m3.check(clf_df[300:], y_true=y_c[300:], pipe=clf)
check("quality_gate_reported", r3["quality_gate"] is not None and
      "accuracy" in r3["quality_gate"],
      "acc={}".format((r3["quality_gate"] or {}).get("accuracy")))
check("quality_gate_passed", r3["passed"],
      "acc={} warnings={}".format((r3["quality_gate"] or {}).get("accuracy"),
                                  len(r3["warnings"])))

if os.path.exists(PKL):
    os.remove(PKL)
print("")
print("================ SUMMARY ================")
print("PASS: {}, FAIL: {}".format(len(PASS), len(FAIL)))
if FAIL:
    print("FAILED:", FAIL)
    sys.exit(1)
print("ALL TESTS PASSED")
