# LLM/决策模型 (easymlops.llm)

类 Jev 生态的决策模型与微调工具集。文档对照 easymlops 0.2.13 实测校正
（mock 引擎/服务契约/tiny 模型 LoRA 全部真实执行；laya 真实推理需 py3.9+，见文末约束）。

## 模块导入

```python
from easymlops.llm import (DecisionModelPipe, DecisionSampleGenerator,
                           LoRAFineTuner, DecisionModelServer)
```

## 1. Jev 生态与决策模型范式

"System One 决策模型"：输入 **state**（文本/JSON/对话）+ **typed questions**，
**单次前向**返回校准概率——非自回归、无文本生成、无解析幻觉、毫秒级。

| 模型族 | 说明 |
|--------|------|
| Jev（TypeSafe） | 托管闭源，范式鼻祖 |
| OneJev（0.8B-27B） | 多模态（截图/照片/视频/文本），Qwen3.5 架构 |
| Jeff（firelex，0.8B/2B） | Jev 兼容零样本分类微调，22-28ms/决策 |
| Laya（421M/322M） | Apache-2.0 本地决策模型，非自回归，CPU 可跑（`pip install laya`） |

三种决策原语：
- **choice**：从选项中选一个标签（路由/意图分类）
- **score**：序数评分量表的期望等级（紧急程度）
- **noul**：P(true) 校准概率（护栏/风险判断）

## 2. DecisionModelPipe（决策 pipe）

```python
import pandas as pd
from easymlops.llm import DecisionModelPipe

df = pd.DataFrame({"text": ["我要退款", "物流太慢了"]})
QUESTIONS = [
    {"name": "intent", "type": "choice", "instructions": "用户意图",
     "criteria": {"refund": "退款", "logistics": "物流", "other": "其他"}},
    {"name": "urgency", "type": "score", "criteria": ["lvl0", "lvl1", "lvl2"]},
    {"name": "is_angry", "type": "noul", "instructions": "是否愤怒语气"},
]
pipe = DecisionModelPipe(questions=QUESTIONS, backend="laya", state_col="text")
pipe.fit(df)
out = pipe.transform(df.copy())   # 追加 intent_pred/intent_refund/... 列
single = pipe.transform_single({"text": "我要退款"})
```

| 参数 | 类型 | 默认值 | 说明 |
|------|------|--------|------|
| questions | list | 必填 | 题目定义（name/type/instructions/criteria） |
| backend | str | "laya" | "laya"(本地 Router) / "service"(Jev 兼容 HTTP) |
| state_col | str | "state" | 输入 state 列名 |
| api_base/api_key | str | None/"EMPTY" | service 后端地址与密钥 |
| min_confidence | float | None | laya 置信度门控（低于弃权） |

输出契约：
- choice → `{name}_pred`（标签）+ `{name}_{opt}`（各选项概率列）
- score → `{name}_pred` + `{name}_level`（等级序号）+ `{name}_{lvl}`（分布）
- noul → `{name}_p`（P(true)）

payload 字段异常时安全降级为 None（含 `{q}_error` 列说明）。

## 3. DecisionSampleGenerator（微调样本生成）

```python
from easymlops.llm import DecisionSampleGenerator

gen = DecisionSampleGenerator(
    questions=[{"name": "intent", "type": "choice", "instructions": "用户意图"}],
    text_col="text", random_state=42)
samples = gen.generate(df, label_map={"intent": "label"})   # → Jev 契约样本
train, val = gen.split(samples, val_ratio=0.2)              # 可复现切分
```

- choice 的 criteria 未显式给出时**从数据派生**；显式给出则为**封闭标签空间**
  （数据中的未知标签行自动跳过，`gen.last_skipped_` 报告）
- noul 标签布尔化兼容 1/0/true/yes/是 等

## 4. LoRAFineTuner（微调接口）

```python
from easymlops.llm import LoRAFineTuner

tuner = LoRAFineTuner("OmniJev/OneJev-0.8B", lora_rank=8, use_qlora=False)
info = tuner.auto_adapt()          # 自动推断 target_modules（扫描全部投影层）
tuner.train_sft(samples, output_dir="adapter_out", epochs=3)   # 通用因果 LM SFT
tuner.train_decision(samples, output_dir="adapter_out")        # Jev 契约样本(causal 骨干)
tuner.load_adapter("adapter_out")  # 挂载 adapter 推理
tuner.merge_and_export("merged")   # 合并导出完整模型(可再服务化)
```

- `auto_adapt()`：扫描 nn.Linear **与 GPT 系 Conv1D**，按名称规则选出注入点；
  扫描失败回退 peft `all-linear`——OneJev/Jeff（Qwen3.5 系）、Laya（ModernBERT 系）、
  GPT 系零配置适配
- `train_decision`（v0.2.27 起）按 model_type 分派：
  - **modernbert/bert/mmbert/laya 系 → `_train_laya_decision`**：laya Agent 真实
    LoRA 训练（marker 选项段 CE；目标 index 按 criteria 顺序——`render_options`
    产出 "key: desc" 勿直接 index；score 题 criteria 是 list）；
    `load_laya_adapter(dir)` 装回 `agent.system_one` 推理。实测 4 样本 2 epochs
    loss 0.166→0.018、可训练参数 0.85%（3.6M/425M）。注意 Agent 必须用 HF repo id
  - causal 系（Qwen3.5 等）把决策样本转 SFT 文本走 `train_sft`
- QLoRA 需 `pip install bitsandbytes`；<1B 模型 LoRA 单卡 8GB 可跑
- 完整四段 demo（数据准备/微调/保存加载/预测，choice+score 混合）见
  `docs/llm_finetune_demo.py`（实测跑通 loss 1.32→0.31）

## 4.1 TextJEPAClassification（文本 JEPA，v0.2.35）

句级表征预测（非 token 级 MLM）的自监督预训练 + 句子分类：

```python
from easymlops.llm.text_jepa import TextJEPAClassification

pipe = TextJEPAClassification(pretrain_epochs=3, epochs=15, lr=1e-2)
pipe.pretrain(corpus)                 # 无标注语料（token 遮蔽 15% [MASK]）
pipe.fit(labeled_df, text_col="text", y=y)
out = pipe.transform(test_df, text_col="text")   # {'label', 'confidence'}
```

- 基于 prajjwal1/bert-tiny（4.4M，CPU 可训，需 transformers）
- 机制：token 遮蔽 → encoder mean-pool → predictor 在表征空间预测
  EMA target 对完整句的表征；默认冻结 trunk 线性探测
- 实测：语义双向正确（refund 0.843 / logistics 0.527）；
  测试 test_text_jepa.py
- 同族变体：TSJEPA/TSJEPAClassification（ts/jepa.py）、
  TabularJEPA（table/jepa.py）、I/V-JEPA（vision/jepa.py，
  VicReg collapse_weight=5.0 防表征塌缩）

## 5. DecisionModelServer（服务化部署模板）

```python
from easymlops.llm import DecisionModelServer

server = DecisionModelServer(pipe)     # pipe 为已装配的 DecisionModelPipe
server.run(host="0.0.0.0", port=8900)  # 或 app = server.build_app() 交给 gunicorn
```

- `POST /v1/systemone` `{"state": ..., "questions": 可选}` → 引擎 payload 透传
  （questions 缺省用 pipe 装配的默认题目；本地 laya 后端支持动态题目）
- `GET /health` → 状态 + 题目清单
- 与客户端对偶：`DecisionModelPipe(backend="service", api_base="http://host:8900")`
  直接指向本服务（验收含闭环互调一致性测试）

## 6. 评估与校准（DecisionModelEvaluator / TemperatureCalibrator）

```python
from easymlops.llm import DecisionModelEvaluator, TemperatureCalibrator

ev = DecisionModelEvaluator(questions=QUESTIONS, n_bins=10)
report = ev.evaluate(df, out, label_map={"intent": "label", "is_angry": "angry"})
print(report["intent"]["accuracy"], report["intent"]["ece"])   # ECE 是 Jev 生态核心指标
print(report["is_angry"]["bins"])                              # 置信度分桶报告

calib = TemperatureCalibrator()
calib.fit(val_p, val_labels)        # 验证集拟合温度(标准 logit 参数化, T>1 降自信)
calibrated_p = calib.transform(test_p)
```

- 评估按题型：choice 准确率（选中项概率为 confidence）、noul AUC（秩统计，无
  sklearn 依赖）、score 等级 MAE；全部附 ECE 与分桶报告
- `label_map` 可部分覆盖（缺标签的题目标记 `skipped`）
- Laya 官方坦承检查点过度自信（multilingual 未拟合温度）——TemperatureCalibrator
  在验证集上拟合 T 最小化 NLL，把过度自信概率拉回校准

## 7. 完整链路

```
表格数据 → DecisionSampleGenerator.generate/split → LoRAFineTuner.train_decision
  → adapter → load_adapter 推理 / merge_and_export 导出
  → DecisionModelServer 服务化 ⇄ DecisionModelPipe(backend="service") 客户端
```

端到端可执行示例见 `docs/llm_decision_demo.ipynb`（mock 引擎 + tiny 模型，CPU 可跑）。

## 8. ONNX 导出（laya 真实线）

```python
from laya import Router
from easymlops.llm.export import export_decision_onnx

router = Router()
result = export_decision_onnx(
    router, "decision.onnx",
    state="I want my money back for this order",
    questions={"refund_intent": {"type": "choice", "instructions": "user intent",
                                 "criteria": {"refund": "wants refund", "other": "unrelated"}}},
    opset_version=14)   # 必须 14: opset 13 不支持 scaled_dot_product_attention
# result: {"path", "inputs"(5 输入), "max_logit_diff"(实测 6.7e-06),
#          "max_act_diff"(1.2e-03, act 值域大用相对阈值), "consistent"}
```

模型本体（laya agent.model，5 输入 input_ids/attention_mask/marker_pos/marker_mask/qtype
→ logits/act）导出后可脱离 torch/transformers 用 onnxruntime 部署；序列构建借 laya 的
build_sequence/collate_items。要求 torch>=2.4 + onnxruntime>=1.19（py3.10）。
表格线对应能力：TabularMLP.export_onnx（tests/test_onnx_export.py，一致性 6e-08）。

真实推理（非 ONNX）走 `DecisionModelPipe(backend="laya")`：模型缓存后离线可跑，
验收见 tests/test_laya_real.py（双向语义 5/5）。

## 版本实测陷阱

- **laya 真实推理需 py3.9+**：transformers>=4.48 才支持 ModernBERT，py3.8 上限 4.46；
  py3.8 环境用 service 后端或 mock。测试开关：设 `EASYMLOPS_TEST_REAL_LAYA=1`
  （checkpoint 经 `HF_ENDPOINT=https://hf-mirror.com` 下载）
- peft 0.13 验证通过（tiny GPT2 CPU LoRA 训练 + adapter 管理 + 合并导出）
- Laya 已知限制（官方文档）：高基数标签空间（>20 选项）精度下降；选项位置偏差；
  multilingual 检查点未拟合温度（需自行校准）
- **三题型 answer 契约差异（v0.2.30 实测，_call_laya 已归一化）**：
  - choice：`{choice, probabilities(键=选项名)}`——概率直接可用
  - score：`{score: 浮点, legend: {idx: 等级}, probabilities: {idx: p}}`——
    **无 level/choice 键**，概率键是 index 字符串；归一化补
    `level=legend[argmax]` 并把概率键映射回等级名
  - noul：`{noul: p, confidence}`——**无 p 键**，归一化补 `p=noul`
  - 消费方经 DecisionModelPipe 输出列时无需感知（已归一化）；直接调
    `agent.system_one` 时需按题型取字段
- 三题型端到端验收：tests/test_laya_real.py（10 项，模型缓存后离线可跑）；
  微调验收 tests/test_laya_finetune.py（4 项）
