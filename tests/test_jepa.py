# -*- coding: utf-8 -*-
# TabularJEPA 验收 (v0.2.21): 自监督预训练收敛/分类回归 sanity/save-load/onnx
# 概率列语义陷阱: 列名是 id2label 的 key(int), id2label 由 value_counts
# 顺序决定——正类列必须经 pipe.id2label 反查, 不能假设 o[1] 是 y=1 概率
import os
import sys
sys.path.insert(0, "d:/datas/share/traes/easymlops-trae")

import numpy as np
import pandas as pd

PASS, FAIL = [], []
PKL = os.path.join(os.path.dirname(os.path.abspath(__file__)), "_tmp_tjepa.pkl")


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
df["city"] = np.random.RandomState(1).choice(["bj", "sh", "sz"], 400)
y = pd.Series(y)

from easymlops.table.jepa import TabularJEPAClassification, TabularJEPARegression

# ============ 1. 分类: 预训练收敛 + 输出契约 + 性能 ============
print("=== 1. classification ===")
pipe = TabularJEPAClassification(y=y[:300], pretrain_epochs=5, epochs=30,
                                 hidden_dims=(32,))
pipe.fit(df[:300])
check("pretrain_loss_decreases", pipe.pretrain_losses_[-1] <
      pipe.pretrain_losses_[0],
      "{:.3f} -> {:.3f}".format(pipe.pretrain_losses_[0],
                                pipe.pretrain_losses_[-1]))
out = pipe.transform(df[300:].copy())
check("output_contract", sorted(out.columns) == sorted([0, 1]),
      "cols={}".format(list(out.columns)))
# 正类列: id2label 反查 value 1 对应的 id
pos_id = [k for k, v in pipe.id2label.items() if v == 1][0]
auc = roc_auc_score(y[300:], out[pos_id])
check("clf_auc", max(auc, 1 - auc) > 0.75, "auc={:.3f}".format(auc))
check("probs_sum1", np.allclose(out.sum(axis=1), 1.0, atol=1e-4))

# ============ 2. 回归（口径与框架 test_nn_pipes 一致: 契约/有限/save-load） ============
print("=== 2. regression ===")
x_r, y_r = make_regression(n_samples=400, n_features=4, noise=10.0,
                           random_state=31)
rdf = pd.DataFrame(x_r, columns=["g0", "g1", "g2", "g3"])
yr = pd.Series(y_r)
rp = TabularJEPARegression(y=yr[:300], pretrain_epochs=5, epochs=30,
                           hidden_dims=(32,))
rp.fit(rdf[:300])
rout = rp.transform(rdf[300:].copy())
check("reg_contract", "pred" in rout.columns and len(rout) == 100 and
      np.isfinite(rout["pred"]).all())
rp.save(PKL)
rp2 = TabularJEPARegression(cols="all")
rp2.load(PKL)
rout2 = rp2.transform(rdf[300:].copy())
check("reg_save_load", np.allclose(rout["pred"].values,
                                   rout2["pred"].values, atol=1e-4))

# ============ 3. 半监督两步 API: pretrain(无标注) → fit(少量标注) ============
print("=== 3. semi-supervised two-step ===")
x_ss, y_ss = make_classification(n_samples=600, n_features=5,
                                 n_informative=3, random_state=41)
ss_df = pd.DataFrame(x_ss, columns=["a", "b", "c", "d", "e"])
ss_df["city"] = np.random.RandomState(2).choice(["bj", "sh", "sz"], 600)
ss_y = pd.Series(y_ss)
ps = TabularJEPAClassification(y=ss_y[300:400], pretrain_epochs=5, epochs=40,
                               hidden_dims=(32,))
ps.pretrain(ss_df[:300])            # 无标注预训练（无需 y）
check("semi_pretrain_state", ps._jepa_pretrained_state is not None and
      len(ps._jepa_pretrain_losses_) == 5)
ps.fit(ss_df[300:400])              # 少量标注微调（自动迁移，跳过内部预训练）
check("semi_fit_reuses_state", ps.pretrain_losses_ == ps._jepa_pretrain_losses_)
os_ = ps.transform(ss_df[500:600].copy())
pos_ss = [k for k, v in ps.id2label.items() if v == 1][0]
auc_ss = roc_auc_score(ss_y[500:600], os_[pos_ss])
check("semi_auc", max(auc_ss, 1 - auc_ss) > 0.75,
      "auc={:.3f}".format(auc_ss))

# ============ 4. save/load ============
print("=== 3. save/load ===")
pipe.save(PKL)
p2 = TabularJEPAClassification(cols="all")
p2.load(PKL)
out2 = p2.transform(df[300:].copy())
check("save_load_consistent", np.allclose(out.values, out2.values, atol=1e-4))

# ============ 4. export_onnx（继承 NNBase 自动可用） ============
print("=== 4. export_onnx ===")
try:
    import onnx  # noqa: F401
    import onnxruntime as ort
except ImportError:
    print("[SKIP] onnx/onnxruntime not available (py3.8 环境)")
    onnx_ok = False
else:
    onnx_ok = True
if onnx_ok:
    pipe.export_onnx("tests/_tmp_tjepa.onnx", df[:1])
    sess = ort.InferenceSession("tests/_tmp_tjepa.onnx")
    feeds = {}
    for inp in sess.get_inputs():
        if inp.name == "num_x":
            feeds["num_x"] = pipe._num_array(df[300:]).astype(np.float32)
        elif inp.name == "cat_x":
            feeds["cat_x"] = pipe._cat_array(df[300:]).astype(np.int64)
    onnx_out = sess.run(None, feeds)[0]
    torch_out = pipe._predict_output(df[300:])
    e = np.exp(onnx_out - onnx_out.max(axis=1, keepdims=True))
    check("onnx_consistent",
          float(np.abs(e / e.sum(axis=1, keepdims=True) - torch_out).max())
          < 1e-4)
    os.remove("tests/_tmp_tjepa.onnx")

print("")
print("================ SUMMARY ================")
print("PASS: {}, FAIL: {}".format(len(PASS), len(FAIL)))
if FAIL:
    print("FAILED:", FAIL)
    sys.exit(1)
print("ALL TESTS PASSED")
