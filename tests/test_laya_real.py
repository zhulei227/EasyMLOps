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

# ============ 5. score 题(DecisionModelPipe 端到端) ============
print("=== 5. score question ===")
score_questions = [{"name": "urgency", "type": "score",
                    "instructions": "urgency level",
                    "criteria": ["lvl0", "lvl1", "lvl2"]}]
spipe = DecisionModelPipe(questions=score_questions, backend="laya",
                          state_col="state")
spipe.fit(pd.DataFrame({"state": ["warmup"]}))
sout = spipe.transform_single({"state": "package not arrived, very urgent!"})
check("score_pred_filled", sout["urgency_pred"] in ("lvl0", "lvl1", "lvl2") and
      sout["urgency_level"] in (0, 1, 2),
      "pred={} level={}".format(sout["urgency_pred"], sout["urgency_level"]))
lvls = (sout["urgency_lvl0"], sout["urgency_lvl1"], sout["urgency_lvl2"])
p_sum = sum(lvls) if None not in lvls else None
check("score_probs_normalized", p_sum is not None and abs(p_sum - 1.0) < 1e-3,
      "sum={}".format(round(p_sum, 4) if p_sum else None))

# 混合题型(choice+score)一次前向
mix_questions = [{"name": "intent", "type": "choice",
                  "instructions": "user intent",
                  "criteria": {"refund": "wants refund", "other": "unrelated"}},
                 score_questions[0]]
mpipe = DecisionModelPipe(questions=mix_questions, backend="laya",
                          state_col="state")
mpipe.fit(pd.DataFrame({"state": ["warmup"]}))
mout = mpipe.transform_single(
    {"state": "I want my money back NOW, this is urgent!"})
check("mix_both_filled", mout["intent_pred"] in ("refund", "other") and
      mout["urgency_pred"] in ("lvl0", "lvl1", "lvl2") and
      None not in (mout["urgency_lvl0"], mout["urgency_lvl1"],
                   mout["urgency_lvl2"]),
      "intent={} urgency={} lvl0={}".format(
          mout["intent_pred"], mout["urgency_pred"], mout["urgency_lvl0"]))

# ============ 6. noul 题 ============
print("=== 6. noul question ===")
npipe = DecisionModelPipe(questions=[{"name": "is_angry", "type": "noul",
                                      "instructions": "angry tone"}],
                          backend="laya", state_col="state")
npipe.fit(pd.DataFrame({"state": ["warmup"]}))
nout = npipe.transform_single(
    {"state": "This is UNACCEPTABLE, I want my money back NOW!!!"})
ncalm = npipe.transform_single({"state": "hello, just a friendly question"})
check("noul_filled", nout["is_angry_p"] is not None and
      ncalm["is_angry_p"] is not None,
      "angry={} calm={}".format(nout["is_angry_p"], ncalm["is_angry_p"]))
if None not in (nout["is_angry_p"], ncalm["is_angry_p"]):
    check("noul_semantic", nout["is_angry_p"] > ncalm["is_angry_p"],
          "angry={:.3f} > calm={:.3f}".format(nout["is_angry_p"],
                                              ncalm["is_angry_p"]))

print("")
print("================ SUMMARY ================")
print("PASS: {}, FAIL: {}".format(len(PASS), len(FAIL)))
if FAIL:
    print("FAILED:", FAIL)
    sys.exit(1)
print("ALL TESTS PASSED")
