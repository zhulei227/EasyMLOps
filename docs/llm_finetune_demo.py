# -*- coding: utf-8 -*-
"""laya 决策模型 LoRA 微调完整 demo。

前置: Python 3.10 + easymlops>=0.2.27 + laya + peft + torch
      pip install easymlops laya peft torch --index-url https://pypi.tuna.tsinghua.edu.cn/simple
首次运行需下载 421M 模型: set HF_ENDPOINT=https://hf-mirror.com
运行: python docs/llm_finetune_demo.py   (模型缓存后 CPU 约 1 分钟)
"""
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

# =====================================================================
# 1. 数据准备: Jev 契约样本 [{"state", "questions", "answers"}]
#    - state: 待判定的业务文本
#    - questions: 决策问题定义 (choice 需 criteria dict; score 需 criteria
#      list; noul 无需 criteria)
#    - answers: 每个问题的标注答案 (answers[q]["choice"] 必须是
#      questions[q]["criteria"] 的某个 key)
# =====================================================================
QUESTIONS = {
    "intent": {"type": "choice",
               "instructions": "用户对订单的核心意图",
               "criteria": {"refund": "想退款",
                            "logistics": "物流咨询",
                            "other": "其他"}},
    "urgency": {"type": "score",
                "instructions": "紧急程度",
                "criteria": ["lvl0", "lvl1", "lvl2"]},
}

SAMPLES = [
    {"state": "我买的东西有问题，要求全额退款",
     "questions": QUESTIONS,
     "answers": {"intent": {"choice": "refund"}, "urgency": {"choice": "lvl2"}}},
    {"state": "把钱退给我，你们这个商品和描述完全不符",
     "questions": QUESTIONS,
     "answers": {"intent": {"choice": "refund"}, "urgency": {"choice": "lvl2"}}},
    {"state": "申请退款已经三天了还没有处理",
     "questions": QUESTIONS,
     "answers": {"intent": {"choice": "refund"}, "urgency": {"choice": "lvl2"}}},
    {"state": "快递单号在哪里可以查到，帮我看看物流信息",
     "questions": QUESTIONS,
     "answers": {"intent": {"choice": "logistics"}, "urgency": {"choice": "lvl0"}}},
    {"state": "包裹显示运输中，大概什么时候能到",
     "questions": QUESTIONS,
     "answers": {"intent": {"choice": "logistics"}, "urgency": {"choice": "lvl0"}}},
    {"state": "地址填错了能不能帮忙改一下收货地址",
     "questions": QUESTIONS,
     "answers": {"intent": {"choice": "logistics"}, "urgency": {"choice": "lvl1"}}},
    {"state": "你们店还有什么优惠活动吗",
     "questions": QUESTIONS,
     "answers": {"intent": {"choice": "other"}, "urgency": {"choice": "lvl0"}}},
    {"state": "随便看看，了解一下店铺",
     "questions": QUESTIONS,
     "answers": {"intent": {"choice": "other"}, "urgency": {"choice": "lvl0"}}},
]
train, test = SAMPLES[:6], SAMPLES[6:]

# =====================================================================
# 2. 微调: LoRAFineTuner.train_decision (modernbert 决策模型真实 LoRA)
#    - peft 注入 encoder 注意力线性层, 仅训练 ~0.85% 参数
#    - 训练目标: 每个 question 的 marker 选项段交叉熵
# =====================================================================
from easymlops.llm.finetune import LoRAFineTuner

ft = LoRAFineTuner("convaiinnovations/laya", lora_rank=8, lora_alpha=16,
                   device="cpu")            # 有 GPU 时 device="cuda"
result = ft.train_decision(train, output_dir="demo_lora_adapter",
                           epochs=3, lr=2e-4)
print("可训练参数: {} / {} = {:.2%}".format(
    result["trainable_params"], result["total_params"],
    result["trainable_params"] / result["total_params"]))
print("各 epoch loss:", [round(l, 4) for l in result["epoch_losses"]])

# =====================================================================
# 3. 模型保存与加载
#    - train_decision 已把 adapter 存到 output_dir (peft 格式)
#    - 加载: 新建 LoRAFineTuner → load_laya_adapter → 拿回 agent 推理
# =====================================================================
assert os.path.exists(os.path.join("demo_lora_adapter", "adapter_config.json"))

ft2 = LoRAFineTuner("convaiinnovations/laya", device="cpu")
agent = ft2.load_laya_adapter("demo_lora_adapter")   # adapter 装回 laya Agent

# =====================================================================
# 4. 预测: agent.system_one 单次前向并行回答所有问题
#    (也可经 DecisionModelPipe(backend="laya") 挂入表格管道)
# =====================================================================
for state in [s["state"] for s in test]:
    out = agent.system_one(state, QUESTIONS)
    intent = out["answers"]["intent"]
    urgency = out["answers"]["urgency"]   # score 题: score/legend/probabilities
    print("state: {}".format(state))
    print("  intent={} probs={}".format(intent["choice"],
                                        intent["probabilities"]))
    print("  urgency={} legend={} confidence={:.3f}".format(
        urgency.get("score"), urgency.get("legend"), urgency["confidence"]))

# 清理 demo 产物
shutil = __import__("shutil")
shutil.rmtree("demo_lora_adapter", ignore_errors=True)
print("done")
