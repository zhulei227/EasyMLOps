# -*- coding: utf-8 -*-
# TextJEPAClassification 验收 (v0.2.21): 文本 JEPA 自监督预训练 + 句子分类
# 基于 prajjwal1/bert-tiny（4.4M，首次需 HF_ENDPOINT=https://hf-mirror.com 下载后缓存）
import os
import sys
sys.path.insert(0, "d:/datas/share/traes/easymlops-trae")

import numpy as np
import pandas as pd

PASS, FAIL = [], []
PKL = os.path.join(os.path.dirname(os.path.abspath(__file__)), "_tmp_text_jepa.pkl")


def check(name, cond, detail=""):
    if cond:
        PASS.append(name)
        print("[PASS] {} {}".format(name, detail))
    else:
        FAIL.append(name)
        print("[FAIL] {} {}".format(name, detail))


refund = ["I want my money back for this order", "please refund my purchase",
          "this is broken, give me a refund", "requesting a full refund now",
          "refund my payment immediately", "I demand my money back"]
logistics = ["where is my package tracking", "track my shipment please",
             "when will my order arrive", "shipping status update needed",
             "my delivery is late", "check the parcel location"]
corpus = refund + logistics

from easymlops.llm.text_jepa import TextJEPAClassification

pipe = TextJEPAClassification(pretrain_epochs=3, epochs=15, lr=1e-2,
                              max_length=32)
pipe.pretrain(corpus * 3)

# 1. 预训练收敛
print("=== 1. pretrain convergence ===")
check("pretrain_loss_decreases", pipe.pretrain_losses_[-1] <
      pipe.pretrain_losses_[0],
      "{:.4f} -> {:.4f}".format(pipe.pretrain_losses_[0],
                                pipe.pretrain_losses_[-1]))

# 2. 分类语义双向正确
print("=== 2. classification ===")
train_df = pd.DataFrame({"text": refund[:4] + logistics[:4]})
y = pd.Series(["refund"] * 4 + ["logistics"] * 4)
pipe.fit(train_df, text_col="text", y=y)
test_df = pd.DataFrame({"text": ["give me my money back",
                                 "where is my parcel"]})
out = pipe.transform(test_df)
check("text_semantic", out.iloc[0]["label"] == "refund" and
      out.iloc[1]["label"] == "logistics",
      "preds={} confs={}".format(list(out["label"]),
                                 [round(c, 3) for c in out["confidence"]]))

# 3. save/load
print("=== 3. save/load ===")
pipe.save(PKL)
p2 = TextJEPAClassification()
p2.load(PKL)
out2 = p2.transform(test_df)
check("save_load_consistent", list(out2["label"]) == list(out["label"]))

if os.path.exists(PKL):
    os.remove(PKL)
print("")
print("================ SUMMARY ================")
print("PASS: {}, FAIL: {}".format(len(PASS), len(FAIL)))
if FAIL:
    print("FAILED:", FAIL)
    sys.exit(1)
print("ALL TESTS PASSED")
