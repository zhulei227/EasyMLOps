# -*- coding: utf-8 -*-
# ModelRegistry 验收 (v0.2.21): 版本化注册/门禁/回滚/清单/删除
import os
import shutil
import json
import sys
sys.path.insert(0, "d:/datas/share/traes/easymlops-trae")

import numpy as np
import pandas as pd
from sklearn.datasets import make_classification

PASS, FAIL = [], []
REG_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "_tmp_registry")


def check(name, cond, detail=""):
    if cond:
        PASS.append(name)
        print("[PASS] {} {}".format(name, detail))
    else:
        FAIL.append(name)
        print("[FAIL] {} {}".format(name, detail))


if os.path.isdir(REG_DIR):
    shutil.rmtree(REG_DIR)

x, y = make_classification(n_samples=300, n_features=5, n_informative=3,
                           random_state=11)
df = pd.DataFrame(x, columns=["f{}".format(i) for i in range(5)])
y = pd.Series(y)
train, test = df[:240].copy(), df[240:].copy()
y_train = y[:240]

from easymlops.table.classification import LGBMClassification
from easymlops.core.registry import ModelRegistry

# 训练两个不同配置的"版本"
pipe_v1 = LGBMClassification(y=y_train, native_init_params={"n_estimators": 30}, use_faster_predictor=False)
pipe_v1.fit(train)
pipe_v2 = LGBMClassification(y=y_train, native_init_params={"n_estimators": 80}, use_faster_predictor=False)
pipe_v2.fit(train)

reg = ModelRegistry(REG_DIR)

# ============ 1. 注册与版本自增 ============
print("=== 1. register ===")
v1 = reg.register(pipe_v1, "churn_lgbm", metrics={"auc": 0.90},
                  tags=["baseline"])
v2 = reg.register(pipe_v2, "churn_lgbm", metrics={"auc": 0.95},
                  tags=["tuned"])
check("register_versions", v1 == 1 and v2 == 2, "v1={} v2={}".format(v1, v2))

# ============ 1.5 easymlops 版本追踪 (v0.2.21 增强) ============
print("=== 1.5 easymlops version tracking ===")
import easymlops
meta_v1 = reg.list_versions("churn_lgbm")[0]
check("meta_records_version",
      meta_v1.get("easymlops_version") == easymlops.__version__,
      "recorded={}".format(meta_v1.get("easymlops_version")))
# 版本不一致告警路径(load 应打印 warning 且仍恢复)
meta_path = os.path.join(REG_DIR, "churn_lgbm", "v1", "meta.json")
with open(meta_path, encoding="utf-8") as f:
    m = json.load(f)
m["easymlops_version"] = "0.0.1"
with open(meta_path, "w", encoding="utf-8") as f:
    json.dump(m, f)
import io as _io
import contextlib
buf = contextlib.redirect_stderr(_io.StringIO())
with buf:
    p_warn = reg.load("churn_lgbm", version=1)
check("version_mismatch_warn_loads", p_warn is not None)
# 恢复真实版本号
m["easymlops_version"] = easymlops.__version__
with open(meta_path, "w", encoding="utf-8") as f:
    json.dump(m, f)
versions = reg.list_versions("churn_lgbm")
check("list_versions", len(versions) == 2 and
      versions[0]["metrics"]["auc"] == 0.90 and
      versions[1]["pipe_class"].endswith("LGBMClassification"))

# ============ 2. 门禁提升 ============
print("=== 2. production gate ===")
try:
    reg.set_production("churn_lgbm", 1, gate=lambda m: m["auc"] > 0.92)
    check("gate_rejects", False, "should have raised")
except Exception as exc:
    check("gate_rejects", "gate rejected" in str(exc), str(exc)[:60])
prev = reg.set_production("churn_lgbm", 2, gate=lambda m: m["auc"] > 0.92)
check("gate_accepts", prev is None)   # 首次提升无上一版

# ============ 3. production 加载与回滚 ============
print("=== 3. load + rollback ===")
loaded = reg.load("churn_lgbm", stage="production")
out = loaded.transform(test.copy())
check("load_production_works", out is not None and len(out) == len(test))
# 推进 v1 到 production 再回滚到 v2
reg.set_production("churn_lgbm", 1)   # 无 gate
rolled = reg.rollback("churn_lgbm")
check("rollback", rolled == 2 and
      reg._read_json(reg._pointer_path("churn_lgbm"))["version"] == 2,
      "rolled_to={}".format(rolled))

# ============ 4. 最新版本加载与删除保护 ============
print("=== 4. latest + delete ===")
latest = reg.load("churn_lgbm")   # version=None → 最新
check("load_latest", latest is not None)
try:
    reg.delete_version("churn_lgbm", 2)   # production 不可删
    check("delete_protects_production", False, "should have raised")
except Exception as exc:
    check("delete_protects_production", "cannot delete production" in str(exc))
reg.delete_version("churn_lgbm", 1)
check("delete_non_production", len(reg.list_versions("churn_lgbm")) == 1)

shutil.rmtree(REG_DIR, ignore_errors=True)
print("")
print("================ SUMMARY ================")
print("PASS: {}, FAIL: {}".format(len(PASS), len(FAIL)))
if FAIL:
    print("FAILED:", FAIL)
    sys.exit(1)
print("ALL TESTS PASSED")
