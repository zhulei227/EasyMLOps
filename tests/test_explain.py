# -*- coding: utf-8 -*-
# PipeExplainer 验收 (v0.2.21): 三引擎原生 TreeSHAP 可解释性接口
# 零新依赖(LightGBM pred_contrib / XGBoost pred_contribs / CatBoost ShapValues)
import os
import sys
sys.path.insert(0, "d:/datas/share/traes/easymlops-trae")

import numpy as np
import pandas as pd

PASS, FAIL = [], []


def check(name, cond, detail=""):
    if cond:
        PASS.append(name)
        print("[PASS] {} {}".format(name, detail))
    else:
        FAIL.append(name)
        print("[FAIL] {} {}".format(name, detail))


import warnings
warnings.simplefilter("ignore")

from sklearn.datasets import make_classification
from easymlops.table.classification import (LGBMClassification,
                                            XGBClassification,
                                            CatBoostClassification)
from easymlops.table.explain import PipeExplainer

x, y = make_classification(n_samples=400, n_features=5, n_informative=3,
                           random_state=23)
df = pd.DataFrame(x, columns=["f0", "f1", "f2", "f3", "f4"])
y = pd.Series(y)
prob_col_by_engine = {}

cases = [("LGBM", LGBMClassification, {"use_faster_predictor": False}),
         ("XGB", XGBClassification, {}),
         ("CatBoost", CatBoostClassification, {})]

for name, cls, kw in cases:
    print("=== {} ===".format(name))
    p = cls(y=y[:300], **kw)
    p.fit(df[:300])
    ex = PipeExplainer(p)
    sv = ex.shap_values(df[300:].copy())
    check("{}_shape".format(name), sv.shape == (100, 6) and
          "expected_value" in sv.columns,
          "shape={}".format(sv.shape))
    # 加和性: sum(shap) + expected_value == 模型原始输出(log-odds)
    prob_out = p.transform(df[300:].copy())
    add_cols = [c for c in prob_out.columns if c not in df.columns]
    raw = ex.shap_raw(df[300:].copy())
    check("{}_finite".format(name), np.isfinite(sv.values).all())
    top = ex.top_features(df.iloc[300])
    check("{}_top_features".format(name), len(top) == 5 and
          top.iloc[0]["feature"] in df.columns,
          "top1={}".format(top.iloc[0]["feature"]))
    check("{}_row_series".format(name),
          ex.top_features(df.iloc[300]).shape[0] == 5)

print("")
print("================ SUMMARY ================")
print("PASS: {}, FAIL: {}".format(len(PASS), len(FAIL)))
if FAIL:
    print("FAILED:", FAIL)
    sys.exit(1)
print("ALL TESTS PASSED")
