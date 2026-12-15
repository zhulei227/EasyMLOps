# -*- coding: utf-8 -*-
# DecisionModelPipe laya 真实后端验收 (v0.2.21, 需 py3.10 + laya 0.3.4)。
# 模型 convaiinnovations/laya (421M) 已缓存后离线可跑; 首次运行需:
#   HF_ENDPOINT=https://hf-mirror.com
import os
import sys
sys.path.insert(0, "d:/datas/share/traes/easymlops-trae")

import pandas as pd

PASS, FAIL = [], []


def check(name, cond, detail=""):
    if cond:
        PASS.append(name)
        print("[PASS] {} {}".format(name, detail))
    else:
        FAIL.append(name)
        print("[FAIL] {} {}".format(name, detail))


try:
    import laya
except ImportError:
    print("[SKIP] laya not installed (py3.8 environment)")
    sys.exit(0)

from easymlops.llm.decision import DecisionModelPipe

questions = [{"name": "refund_intent", "type": "choice",
              "instructions": "user intent about the order",
              "criteria": {"refund": "wants refund", "other": "unrelated"}}]
pipe = DecisionModelPipe(questions=questions, backend="laya",
                         state_col="state")
pipe.fit(pd.DataFrame({"state": ["warmup"]}))

# 1. 语义正确: 退款意图 → refund
out = pipe.transform_single({"state": "I want my money back for this order"})
check("laya_pred_refund", out["refund_intent_pred"] == "refund",
      "pred={}".format(out["refund_intent_pred"]))
# 2. 概率列非 None 且归一(归一化修复后 laya probabilities 展平到顶层)
p_refund, p_other = out["refund_intent_refund"], out["refund_intent_other"]
check("laya_probs_populated", p_refund is not None and p_other is not None,
      "refund={} other={}".format(p_refund, p_other))
if p_refund is not None and p_other is not None:
    check("laya_probs_sum1", abs(p_refund + p_other - 1.0) < 1e-6)
# 3. 相反语义 → other 概率更高
out2 = pipe.transform_single({"state": "just browsing, nothing to see here"})
check("laya_pred_other", out2["refund_intent_pred"] == "other" or
      out2["refund_intent_other"] > out2["refund_intent_refund"],
      "pred={} refund={} other={}".format(
          out2["refund_intent_pred"], out2["refund_intent_refund"],
          out2["refund_intent_other"]))
# 4. 批量 transform
df = pd.DataFrame({"state": ["I want my money back", "hello world"]})
bout = pipe.transform(df.copy())
check("laya_batch", len(bout) == 2 and
      "refund_intent_pred" in bout.columns)

print("")
print("================ SUMMARY ================")
print("PASS: {}, FAIL: {}".format(len(PASS), len(FAIL)))
if FAIL:
    print("FAILED:", FAIL)
    sys.exit(1)
print("ALL TESTS PASSED")
