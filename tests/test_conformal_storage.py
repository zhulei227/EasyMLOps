# -*- coding: utf-8 -*-
# (v0.2.21) ConformalPrediction 覆盖率实证 + LocalStorage 基本覆盖(含注入防护)
import os
import sys
import tempfile
import time
sys.path.insert(0, "d:/datas/share/traes/easymlops-trae")

import numpy as np
import pandas as pd

PASS, FAIL = [], []
PKL = os.path.join(os.path.dirname(os.path.abspath(__file__)), "_tmp_cp.pkl")


def check(name, cond, detail=""):
    if cond:
        PASS.append(name)
        print("[PASS] {} {}".format(name, detail))
    else:
        FAIL.append(name)
        print("[FAIL] {} {}".format(name, detail))


rng = np.random.RandomState(17)

# ============ 1. ConformalPrediction 覆盖率实证 ============
print("=== 1. conformal coverage ===")
from easymlops.table.postprocess import ConformalPrediction

n_cp = 2000
y_true = rng.normal(0, 10, n_cp)
y_pred = y_true + rng.normal(0, 2, n_cp)   # 残差 ~ N(0, 2)
calib = pd.DataFrame({"pred": y_pred[:1000]})
test = pd.DataFrame({"pred": y_pred[1000:]})
cp = ConformalPrediction(col="pred", y=y_true[:1000], alpha=0.1)
cp.fit(calib)
out = cp.transform(test.copy())
check("cp_interval_cols", "pred_lower" in out.columns and
      "pred_upper" in out.columns and out["pred_lower"].iloc[0] <
      out["pred_upper"].iloc[0])
# 覆盖率: 真实值落入区间的比例应接近 90%
covered = ((y_true[1000:] >= out["pred_lower"].values) &
           (y_true[1000:] <= out["pred_upper"].values)).mean()
check("cp_coverage_near_90", 0.86 < covered < 0.94,
      "coverage={:.3f} q={:.2f}".format(covered, cp.q_))
cp.save(PKL)
cp2 = ConformalPrediction(col="pred")
cp2.load(PKL)
check("cp_save_load", abs(cp2.q_ - cp.q_) < 1e-9)
s_cp = cp.transform_single({"pred": 5.0})
check("cp_single", abs(s_cp["pred_upper"] - s_cp["pred_lower"] - 2 * cp.q_) < 1e-9)

# ============ 2. LocalStorage(注入防护固化) ============
print("=== 2. LocalStorage ===")
try:
    from easymlops.table.storage.local_storage import LocalStorage
    HAS_STORAGE = True
except ImportError as exc:
    HAS_STORAGE = False
    print("[SKIP] storage deps: {}".format(exc))

if HAS_STORAGE:
    db = os.path.join(tempfile.gettempdir(), "_ls_test.db")
    if os.path.exists(db):
        os.remove(db)
    ls = LocalStorage(cols=["value"], db_name=db, table_name="ls_test")
    df = pd.DataFrame({"value": [1.0, 2.0]})
    ls.fit(df)
    # 含 SQL 注入形态的 key 正常写入
    ls.transform_single({"value": 3.5},
                        storage_base_dict={"key": "rob'; drop table ls_test;--"})
    ls.transform_single({"value": 9.9}, storage_base_dict={"key": "normal"})
    time.sleep(0.5)
    r1 = ls.select_key("rob'; drop table ls_test;--")
    r2 = ls.select_key("normal")
    check("ls_injection_literal", len(r1) == 1 and
          float(r1["value"].iloc[0]) == 3.5)
    check("ls_table_alive", len(r2) == 1)
    # where 原生 SQL 接口(文档化行为)
    r3 = ls.where("value > 3", limit=10)
    check("ls_where", len(r3) == 2)
    ls.set_stop()
    try:
        os.remove(db)
    except Exception:
        pass

if os.path.exists(PKL):
    os.remove(PKL)
print("")
print("================ SUMMARY ================")
print("PASS: {}, FAIL: {}".format(len(PASS), len(FAIL)))
if FAIL:
    print("FAILED:", FAIL)
    sys.exit(1)
print("ALL TESTS PASSED")
