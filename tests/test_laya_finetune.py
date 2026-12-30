# -*- coding: utf-8 -*-
# LoRAFineTuner laya 真实微调验收 (v0.2.21, 需 py3.10 + laya 0.3.4)。
# 模型 convaiinnovations/laya 已缓存后离线可跑(421M CPU 训练约 30s);
# 首次运行需 HF_ENDPOINT=https://hf-mirror.com
import os
import shutil
import sys
sys.path.insert(0, "d:/datas/share/traes/easymlops-trae")

PASS, FAIL = [], []
ADAPTER = os.path.join(os.path.dirname(os.path.abspath(__file__)), "_tmp_laya_ft")


def check(name, cond, detail=""):
    if cond:
        PASS.append(name)
        print("[PASS] {} {}".format(name, detail))
    else:
        FAIL.append(name)
        print("[FAIL] {} {}".format(name, detail))


try:
    import laya
    import peft
    import torch
except ImportError as exc:
    print("[SKIP] requires laya + peft + torch: {}".format(exc))
    sys.exit(0)

from easymlops.llm.finetune import LoRAFineTuner

QUESTIONS = {"refund_intent": {"type": "choice", "instructions": "user intent",
                               "criteria": {"refund": "wants refund",
                                            "other": "unrelated"}}}
SAMPLES = [{"state": s, "questions": QUESTIONS,
            "answers": {"refund_intent": {"choice": c}}}
           for s, c in [("I want my money back for this order", "refund"),
                        ("please refund my purchase", "refund"),
                        ("where is my package tracking", "other"),
                        ("just browsing the store", "other")]]

ft = LoRAFineTuner("convaiinnovations/laya", lora_rank=8, lora_alpha=16,
                   device="cpu")
result = ft.train_decision(SAMPLES, output_dir=ADAPTER, epochs=2, lr=2e-4)
check("finetune_params", result["trainable_params"] < result["total_params"],
      "{:.2%}".format(result["trainable_params"] / result["total_params"]))
check("finetune_loss_decreases", result["epoch_losses"][-1] <
      result["epoch_losses"][0],
      "losses={}".format([round(l, 4) for l in result["epoch_losses"]]))
check("finetune_adapter_saved", os.path.exists(os.path.join(
    ADAPTER, "adapter_config.json")))

# adapter 装回 agent 真实推理
agent = ft.load_laya_adapter(ADAPTER)
out = agent.system_one("where can I track my package", QUESTIONS)
ans = out["answers"]["refund_intent"]
check("finetune_infer_works", ans["choice"] in ("refund", "other") and
      isinstance(ans["probabilities"], dict) and
      abs(sum(ans["probabilities"].values()) - 1.0) < 1e-3,
      "pred={} probs={}".format(ans["choice"], ans["probabilities"]))

shutil.rmtree(ADAPTER, ignore_errors=True)
print("")
print("================ SUMMARY ================")
print("PASS: {}, FAIL: {}".format(len(PASS), len(FAIL)))
if FAIL:
    print("FAILED:", FAIL)
    sys.exit(1)
print("ALL TESTS PASSED")
