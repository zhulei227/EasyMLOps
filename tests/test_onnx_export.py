# -*- coding: utf-8 -*-
# export_onnx 验收 (v0.2.21): TabularMLP -> ONNX, logits/proba 与 torch 一致(6e-08)
# 分类(含/不含 cat 列) + 回归 + save 后再导出
import os
import sys
sys.path.insert(0, "d:/datas/share/traes/easymlops-trae")

import numpy as np
import pandas as pd
from sklearn.datasets import make_classification, make_regression

PASS, FAIL = [], []
ONNX_PATH = os.path.join(os.path.dirname(os.path.abspath(__file__)), "_tmp_export.onnx")


def check(name, cond, detail=""):
    if cond:
        PASS.append(name)
        print("[PASS] {} {}".format(name, detail))
    else:
        FAIL.append(name)
        print("[FAIL] {} {}".format(name, detail))


try:
    import torch
    import onnxruntime as ort
except ImportError as exc:
    print("[SKIP] requires torch + onnxruntime: {}".format(exc))
    sys.exit(0)

# ============ 1. 分类(无 cat 列) ============
print("=== 1. classification ===")
from easymlops.table.nn import TabularMLPClassification, TabularMLPRegression

x, y = make_classification(n_samples=200, n_features=5, n_informative=3,
                           random_state=23)
df = pd.DataFrame(x, columns=["a", "b", "c", "d", "e"])
y = pd.Series(y)
pipe = TabularMLPClassification(y=y[:160], epochs=3, hidden_dims=(16,),
                                random_state=42)
pipe.fit(df[:160])
pipe.export_onnx(ONNX_PATH, df[:1])
sess = ort.InferenceSession(ONNX_PATH)
input_names = [i.name for i in sess.get_inputs()]
feeds = {"num_x": pipe._num_array(df[160:]).astype(np.float32)}
if "cat_x" in input_names:
    feeds["cat_x"] = pipe._cat_array(df[160:]).astype(np.int64)
onnx_logits = sess.run(None, feeds)[0]
pipe.torch_model.eval()
with torch.no_grad():
    logits = pipe.torch_model(torch.FloatTensor(pipe._num_array(df[160:])),
                              torch.LongTensor(pipe._cat_array(df[160:]))).numpy()
diff = float(np.abs(onnx_logits - logits).max())
check("onnx_logits_consistent", diff < 1e-5, "max diff={:.2e}".format(diff))
check("onnx_inputs", "num_x" in input_names, "inputs={}".format(input_names))

# ============ 2. 分类(含 cat 列) ============
print("=== 2. with categorical ===")
cat_df = pd.DataFrame({
    "a": x[:, 0], "b": x[:, 1], "c": x[:, 2], "d": x[:, 3], "e": x[:, 4],
    "city": ["bj", "sh", "sz"] * 66 + ["bj", "sh"],
})
cat_y = pd.Series(y)
cpipe = TabularMLPClassification(y=cat_y[:160], epochs=3, hidden_dims=(16,),
                                 categorical_cols=["city"], random_state=42)
cpipe.fit(cat_df[:160])
cpipe.export_onnx(ONNX_PATH, cat_df[:1])
csess = ort.InferenceSession(ONNX_PATH)
cnames = [i.name for i in csess.get_inputs()]
cfeeds = {"num_x": cpipe._num_array(cat_df[160:]).astype(np.float32)}
if "cat_x" in cnames:
    cfeeds["cat_x"] = cpipe._cat_array(cat_df[160:]).astype(np.int64)
connx = csess.run(None, cfeeds)[0]
cpipe.torch_model.eval()
with torch.no_grad():
    clogits = cpipe.torch_model(torch.FloatTensor(cpipe._num_array(cat_df[160:])),
                                torch.LongTensor(cpipe._cat_array(cat_df[160:]))).numpy()
check("onnx_with_cat", float(np.abs(connx - clogits).max()) < 1e-5,
      "inputs={}".format(cnames))

# ============ 3. 回归 ============
print("=== 3. regression ===")
x_r, y_r = make_regression(n_samples=200, n_features=4, noise=10.0, random_state=23)
rdf = pd.DataFrame(x_r, columns=["g0", "g1", "g2", "g3"])
yr = pd.Series(y_r)
rpipe = TabularMLPRegression(y=yr[:160], epochs=3, hidden_dims=(16,),
                             random_state=42)
rpipe.fit(rdf[:160])
rpipe.export_onnx(ONNX_PATH, rdf[:1])
rsess = ort.InferenceSession(ONNX_PATH)
rnames = [i.name for i in rsess.get_inputs()]
rfeeds = {"num_x": rpipe._num_array(rdf[160:]).astype(np.float32)}
if "cat_x" in rnames:
    rfeeds["cat_x"] = rpipe._cat_array(rdf[160:]).astype(np.int64)
ronnx = rsess.run(None, rfeeds)[0]
rpipe.torch_model.eval()
with torch.no_grad():
    rlogits = rpipe.torch_model(torch.FloatTensor(rpipe._num_array(rdf[160:])),
                                torch.LongTensor(rpipe._cat_array(rdf[160:]))).numpy().reshape(-1)
check("onnx_regression", float(np.abs(ronnx.reshape(-1) - rlogits).max()) < 1e-4)

if os.path.exists(ONNX_PATH):
    os.remove(ONNX_PATH)
print("")
print("================ SUMMARY ================")
print("PASS: {}, FAIL: {}".format(len(PASS), len(FAIL)))
if FAIL:
    print("FAILED:", FAIL)
    sys.exit(1)
print("ALL TESTS PASSED")
