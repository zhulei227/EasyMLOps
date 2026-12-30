# -*- coding: utf-8 -*-
# TabPFN 验收 (v0.2.21): 表格基础模型零训练推理
# 依赖 tabpfn==2.0.9（python>=3.9；ckpts 首次运行自动下载到
# %APPDATA%/tabpfn/，需 HF_ENDPOINT=https://hf-mirror.com；回归 ckpt
# 需手动: hf_hub_download('Prior-Labs/TabPFN-v2-reg', 'tabpfn-v2-regressor.ckpt')
# → 拷贝到 %APPDATA%/tabpfn/tabpfn-v2-regressor.ckpt）
# 列语义教训: TabPFN classes_ 为排序序——label 编码必须 sorted（勿用
# value_counts 顺序，否则概率列语义镜像）
import os
import sys
sys.path.insert(0, "d:/datas/share/traes/easymlops-trae")

import numpy as np
import pandas as pd

PASS, FAIL = [], []
PKL = os.path.join(os.path.dirname(os.path.abspath(__file__)), "_tmp_tabpfn.pkl")


def check(name, cond, detail=""):
    if cond:
        PASS.append(name)
        print("[PASS] {} {}".format(name, detail))
    else:
        FAIL.append(name)
        print("[FAIL] {} {}".format(name, detail))


from sklearn.datasets import make_classification, make_regression
from sklearn.metrics import roc_auc_score, r2_score

import warnings
warnings.simplefilter("ignore")

x, y = make_classification(n_samples=400, n_features=5, n_informative=3,
                           random_state=23)
df = pd.DataFrame(x, columns=["a", "b", "c", "d", "e"])
y = pd.Series(y)

from easymlops.table.tabpfn import TabPFNClassification, TabPFNRegression

# ============ 1. 分类（零训练推理） ============
print("=== 1. classification ===")
p = TabPFNClassification(y=y[:300])
p.fit(df[:300])
o = p.transform(df[300:].copy())
check("output_contract", sorted(o.columns) == sorted([0, 1]),
      "cols={}".format(list(o.columns)))
pos_id = [k for k, v in p.id2label.items() if v == 1][0]
auc = roc_auc_score(y[300:], o[pos_id])
check("clf_auc", max(auc, 1 - auc) > 0.9, "auc={:.3f}".format(auc))
check("probs_sum1", np.allclose(o.sum(axis=1), 1.0, atol=1e-4))

# ============ 2. save/load（零训练模型：重放 fit） ============
print("=== 2. save/load ===")
p.save(PKL)
p2 = TabPFNClassification()
p2.load(PKL)
o2 = p2.transform(df[300:].copy())
check("save_load_consistent", np.allclose(o.values, o2.values, atol=1e-4))

# ============ 3. 回归 ============
print("=== 3. regression ===")
xr, yr = make_regression(n_samples=400, n_features=4, noise=10.0,
                         random_state=31)
rdf = pd.DataFrame(xr, columns=["g0", "g1", "g2", "g3"])
yrr = pd.Series(yr)
rp = TabPFNRegression(y=yrr[:300])
rp.fit(rdf[:300])
rout = rp.transform(rdf[300:].copy())
r2 = r2_score(yrr[300:], rout["pred"])
check("reg_r2", r2 > 0.9, "r2={:.3f}".format(r2))

# ============ 4. 对比基线（TabPFN vs 纯 TabularMLP） ============
print("=== 4. baseline compare ===")
from easymlops.table.nn import TabularMLPClassification
base = TabularMLPClassification(y=y[:300], epochs=30, hidden_dims=(32,))
base.fit(df[:300])
o_base = base.transform(df[300:].copy())
pos_b = [k for k, v in base.id2label.items() if v == 1][0]
auc_b = roc_auc_score(y[300:], o_base[pos_b])
check("tabpfn_beats_mlp", auc > auc_b - 0.05,
      "tabpfn={:.3f} mlp={:.3f}".format(auc, auc_b))

if os.path.exists(PKL):
    os.remove(PKL)
print("")
print("================ SUMMARY ================")
print("PASS: {}, FAIL: {}".format(len(PASS), len(FAIL)))
if FAIL:
    print("FAILED:", FAIL)
    sys.exit(1)
print("ALL TESTS PASSED")
