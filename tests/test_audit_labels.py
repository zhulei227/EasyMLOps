# -*- coding: utf-8 -*-
# audit_labels 验收 (v0.2.21): 标签错误检测（cleanlab 思路）
# 机制: K 折 OOF 概率 × 类内自置信; 注入错标 → 检出召回断言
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
from easymlops.table.validation import audit_labels

x, y = make_classification(n_samples=600, n_features=6, n_informative=4,
                           n_clusters_per_class=1, random_state=41)
df = pd.DataFrame(x, columns=["f0", "f1", "f2", "f3", "f4", "f5"])
y = pd.Series(y)

# 注入 12% 错标（交换二分类标签）
rng = np.random.RandomState(7)
y_corrupt = y.copy()
flip_idx = rng.choice(len(y), size=int(len(y) * 0.12), replace=False)
y_corrupt.iloc[flip_idx] = 1 - y_corrupt.iloc[flip_idx]
true_flipped = set(flip_idx.tolist())

# ============ 1. 检出召回（主价值） ============
print("=== 1. detection recall ===")
rep = audit_labels(df, y_corrupt)
suspect = set(rep["suspect_rows"])
recall = len(suspect & true_flipped) / len(true_flipped)
check("recall", recall > 0.8,
      "recall={:.3f} (suspect={} / flipped={})".format(
          recall, len(suspect), len(true_flipped)))
check("report_fields", all(k in rep for k in
      ("suspect_rows", "suggested_labels", "scores", "per_class",
       "n_checked", "warnings")))

# ============ 2. 干净标签误报率 ============
print("=== 2. false alarm ===")
rep_clean = audit_labels(df, y)
far = len(rep_clean["suspect_rows"]) / len(y)
check("false_alarm_reasonable", far < 0.4,
      "suspect_rate={:.3f} (cleanlab 类阈值法天然宽泛, 人工复核定位)".format(far))

# ============ 3. suggested_labels 弱参考语义 ============
print("=== 3. suggested labels ===")
check("suggested_is_dict", isinstance(rep["suggested_labels"], dict),
      "n={} (弱参考: margin 过滤, 需人工复核)".format(
          len(rep["suggested_labels"])))

# ============ 4. 自定义 pipe（deepcopy K 折） ============
print("=== 4. custom pipe ===")
from easymlops.table.classification import LGBMClassification
custom = lambda y_fold: LGBMClassification(y=y_fold)
rep_c = audit_labels(df, y_corrupt, pipe=custom)
recall_c = len(set(rep_c["suspect_rows"]) & true_flipped) / len(true_flipped)
check("custom_pipe_works", recall_c > 0.7, "recall={:.3f}".format(recall_c))

print("")
print("================ SUMMARY ================")
print("PASS: {}, FAIL: {}".format(len(PASS), len(FAIL)))
if FAIL:
    print("FAILED:", FAIL)
    sys.exit(1)
print("ALL TESTS PASSED")
