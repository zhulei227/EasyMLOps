# -*- coding: utf-8 -*-
# export_decision_onnx 验收 (v0.2.21): 决策模型本体(5输入→logits/act)→ONNX
# 需 py3.10 + laya 0.3.4 + 模型缓存(首次 HF_ENDPOINT=https://hf-mirror.com)
import os
import sys
sys.path.insert(0, "d:/datas/share/traes/easymlops-trae")

PASS, FAIL = [], []
ONNX_PATH = os.path.join(os.path.dirname(os.path.abspath(__file__)), "_tmp_decision.onnx")


def check(name, cond, detail=""):
    if cond:
        PASS.append(name)
        print("[PASS] {} {}".format(name, detail))
    else:
        FAIL.append(name)
        print("[FAIL] {} {}".format(name, detail))


try:
    import laya
    import torch
    import onnxruntime as ort
except ImportError as exc:
    print("[SKIP] requires laya + torch + onnxruntime: {}".format(exc))
    sys.exit(0)

from laya import Router
from easymlops.llm.export import export_decision_onnx

QUESTIONS = {"refund_intent": {"type": "choice", "instructions": "user intent",
                               "criteria": {"refund": "wants refund",
                                            "other": "unrelated"}}}

router = Router()
result = export_decision_onnx(router, ONNX_PATH,
                              state="I want my money back for this order",
                              questions=QUESTIONS, opset_version=14)
check("decision_onnx_exported", os.path.exists(ONNX_PATH))
check("decision_onnx_consistent", result["consistent"],
      "logit={:.2e} act={:.2e}".format(result["max_logit_diff"],
                                       result["max_act_diff"]))
check("decision_onnx_inputs", result["inputs"] == [
    "input_ids", "attention_mask", "marker_pos", "marker_mask", "qtype"])

# onnxruntime 独立加载验证
sess = ort.InferenceSession(ONNX_PATH)
names = [i.name for i in sess.get_inputs()]
out_names = [o.name for o in sess.get_outputs()]
check("decision_onnx_graph", set(names) == set(result["inputs"]) and
      out_names == ["logits", "act"],
      "outs={}".format(out_names))

if os.path.exists(ONNX_PATH):
    os.remove(ONNX_PATH)
print("")
print("================ SUMMARY ================")
print("PASS: {}, FAIL: {}".format(len(PASS), len(FAIL)))
if FAIL:
    print("FAILED:", FAIL)
    sys.exit(1)
print("ALL TESTS PASSED")
