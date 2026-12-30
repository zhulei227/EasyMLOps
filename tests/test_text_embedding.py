# -*- coding: utf-8 -*-
# TextEmbeddingPipe 验收 (v0.2.15): 真实预训练模型(需网络下载 ~90MB, 可用
# HF_ENDPOINT=https://hf-mirror.com 加速; 已缓存后离线可跑)
import os
import sys
sys.path.insert(0, "d:/datas/share/traes/easymlops-trae")

import numpy as np
import pandas as pd

PASS, FAIL = [], []
PKL = os.path.join(os.path.dirname(os.path.abspath(__file__)), "_tmp_emb.pkl")


def check(name, cond, detail=""):
    if cond:
        PASS.append(name)
        print("[PASS] {} {}".format(name, detail))
    else:
        FAIL.append(name)
        print("[FAIL] {} {}".format(name, detail))


df = pd.DataFrame({
    "text": ["I love this movie", "This film is great",
             "Stock market crash today", "The economy is falling"],
    "city": ["bj", "sh", "bj", "sz"],
})
train, test = df[:3].copy(), df[3:].copy()

try:
    from easymlops.table.text_features import TextEmbeddingPipe
    pipe = TextEmbeddingPipe(cols="text", batch_size=2)
    pipe.fit(train)
except Exception as exc:
    print("[SKIP] model download failed: {}".format(str(exc)[:150]))
    print("tip: set HF_ENDPOINT=https://hf-mirror.com")
    sys.exit(0)

out = pipe.transform(test.copy())
emb_cols = [c for c in out.columns if "_emb_" in c]
check("emb_dims_384", len(emb_cols) == 384,
      "dims={}".format(len(emb_cols)))
check("emb_normalized", all(abs(np.linalg.norm(out[emb_cols].iloc[i].values) - 1.0) < 1e-6
                            for i in range(len(out))))

# 语义一致性: 相似句对余弦 > 无关句对(直接编码对照)
v_sim_a = pipe._encode(["I love this movie"])[0]
v_sim_b = pipe._encode(["This film is great"])[0]
v_unrel = pipe._encode(["Stock market crash today"])[0]
cos_similar = float(np.dot(v_sim_a, v_sim_b))
cos_unrelated = float(np.dot(v_sim_a, v_unrel))
check("emb_semantic_consistency", cos_similar > cos_unrelated + 0.1,
      "similar={:.3f} unrelated={:.3f}".format(cos_similar, cos_unrelated))

# save/load: 配置持久化 + 模型重建
pipe.save(PKL)
pipe2 = TextEmbeddingPipe(cols="text")
pipe2.load(PKL)
check("emb_save_load_config", pipe2.model_name == pipe.model_name and
      pipe2.normalize == pipe.normalize)
out2 = pipe2.transform(test.copy())
check("emb_save_load_output", np.allclose(out[emb_cols].values,
                                          out2[emb_cols].values, atol=1e-9))

# transform_single(完整输入行)
single = pipe.transform_single({"text": "great film", "city": "bj"})
check("emb_single", len([k for k in single if "_emb_" in k]) == 384)

# 多列支持
pipe3 = TextEmbeddingPipe(cols=["text", "city"], batch_size=2)
pipe3.fit(train)
out3 = pipe3.transform(test.copy())
n_cols = len([c for c in out3.columns if "_emb_" in c])
check("emb_multi_col", n_cols == 384 * 2, "cols={}".format(n_cols))

# LGBM 消费嵌入特征(集成冒烟)
import lightgbm as lgb
model = lgb.LGBMClassifier(n_estimators=10, verbosity=-1, random_state=42)
y = pd.Series(["pos", "pos", "neg"])
train_emb = pipe.transform(train.copy())[emb_cols]
model.fit(train_emb, y)
pred = model.predict(out[emb_cols])
check("emb_consumed_by_lgbm", len(pred) == len(out))

# ============ 中文模型 bge-small-zh-v1.5 (512 维) ============
print("=== chinese bge-small-zh-v1.5 ===")
try:
    zh_df = pd.DataFrame({"text": ["我要退款", "物流太慢了", "今天股市大跌"]})
    zpipe = TextEmbeddingPipe(cols="text", model_name="BAAI/bge-small-zh-v1.5")
    zpipe.fit(zh_df)
    zout = zpipe.transform(zh_df.copy())
    zcols = [c for c in zout.columns if "_emb_" in c]
    check("zh_dims_512", len(zcols) == 512, "dims={}".format(len(zcols)))
    sim_v = zpipe._encode(["我想退货"])[0]
    cos_refund = float(np.dot(zout[zcols].iloc[0].values, sim_v))
    cos_unrel = float(np.dot(zout[zcols].iloc[0].values, zout[zcols].iloc[2].values))
    check("zh_semantic_consistency", cos_refund > cos_unrel + 0.1,
          "refund={:.3f} unrelated={:.3f}".format(cos_refund, cos_unrel))
    check("zh_normalized", abs(np.linalg.norm(zout[zcols].iloc[0].values) - 1.0) < 1e-6)
except Exception as exc:
    print("[SKIP] chinese model failed: {}".format(str(exc)[:150]))

if os.path.exists(PKL):
    os.remove(PKL)
print("")
print("================ SUMMARY ================")
print("PASS: {}, FAIL: {}".format(len(PASS), len(FAIL)))
if FAIL:
    print("FAILED:", FAIL)
    sys.exit(1)
print("ALL TESTS PASSED")
