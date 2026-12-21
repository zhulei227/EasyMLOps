# 14. JEPA 家族（自监督表征预训练，v0.2.31-0.2.35）

Joint-Embedding Predictive Architecture（LeCun 路线）的框架内实现：
在【表征空间】预测被遮蔽目标的表征（不重建原始数据），target encoder
为 context encoder 的 EMA 影子（stop-gradient）。五变体覆盖五模态，
全部纯 torch（TextJEPA 需 transformers 加载 encoder），34 项验收全绿。

## 0. 统一机制与共享基建

```
遮蔽输入 x_ctx → context encoder E → predictor P → ŝ ≈ s_y   ← MSE 于表征空间
完整输入 x     → EMA target encoder → s_y                    （stop-gradient）
```

| 共享原则 | 说明 |
|---------|------|
| 表征空间损失 | 不重建像素/原值，只预测目标表征——学到更抽象的语义 |
| EMA target encoder | 动量 0.99 缓慢跟随，防坍缩的第一道防线 |
| 线性探测下游 | 默认冻结迁移的 trunk 只训 final 头（防小标注带偏） |
| 两步半监督 API | `pretrain(无标注)` → `fit(少量标注)`——五变体全支持（v0.2.33 TabularJEPA；v0.2.36 TSJEPA/TSJEPAClassification；TextJEPA/I-V-JEPA 内建） |
| 模块函数勿 mixin | 框架 get_params 按 `__base__` 链遍历，插入非
  TablePipeObjectBase 子类的 mixin 会使遍历提前终止（存档缺框架字段） |

## 1. TSJEPA — 时序 forecast（`easymlops/ts/jepa.py`，v0.2.31；v0.2.36 半监督）

```python
from easymlops.ts.jepa import TSJEPA
pipe = TSJEPA(time_period=64, forecast_horizon=7, patch_len=16, stride=16,
              d_model=32, nhead=4, pretrain_epochs=10, epochs=60)
pipe.fit(ts_df)
out = pipe.transform(ts_df)          # forecast_horizon 行预测
```

- patch（unfold）+ TransformerEncoder + mean 池化；context 75% patches
  预测尾部 25% patches 表征
- 兼容 TorchForecastMixin（权重持久化/单条流式 `_predict_first_step`）
- 实测：周期序列 forecast MAE 0.348（噪声 std 0.5）
- 半监督：`pipe.pretrain(unlabeled_ts)` → `pipe.fit(labeled_ts)`（自动迁移
  EMA 权重）
- 序列化：`udf_set_params` **先恢复维度属性再 load state_dict**

## 2. TSJEPAClassification — 时序分类/异常检测（v0.2.34；v0.2.36 半监督）

```python
from easymlops.ts.jepa import TSJEPAClassification
pipe = TSJEPAClassification(time_period=48, pretrain_epochs=10,
                            epochs=200, lr=1e-2)
pipe.fit(ts_df, y=labels)            # y 与行对齐，每窗取窗末标签
out = pipe.transform(ts_df)          # {'label', 'confidence'}（末窗）
```

- **分类头 head-only 训练需 epochs=200/lr=1e-2 级别**（lr 1e-3/30 epochs
  欠拟合）
- 非 forecast 版无 `_after_fit_`——fit 显式设 `input_col_names`/
  `output_col_names`
- 半监督：`pipe.pretrain(unlabeled_ts)` → `pipe.fit(ts_df, y=labels)`
- 窗口 < 2×patch_len 时跳过预训练（划分防护：
  `ctx_len=min(max(patch_len,0.75L), L-patch_len)`）
- 实测：异常段（幅值 1.6×）双向语义正确

## 3. TabularJEPA — 表格分类/回归/半监督（`easymlops/table/jepa.py`，v0.2.32/33）

```python
from easymlops.table.jepa import TabularJEPAClassification
pipe = TabularJEPAClassification(y=y_labeled, pretrain_epochs=5, epochs=30)
pipe.pretrain(unlabeled_df)          # 无标注预训练（无需 y）
pipe.fit(labeled_df)                 # 少量标注微调（自动迁移权重）
out = pipe.transform(test_df)        # 概率列（契约同 TabularMLPClassification）
```

- 列遮蔽：数值置 0（=标准化后均值）、类别置未知 token（index 0）
- **必须直接继承下游类**（勿插 mixin，见上）；继承 export_onnx/save/load
- **概率列名是 id2label 的 key（int，value_counts 顺序决定）——正类列
  必须经 `pipe.id2label` 反查**
- 实测：分类 auc 0.921-0.925；半监督 300 无标注+100 标注 auc 0.885-0.932

## 4. TextJEPAClassification — 文本句子分类（`easymlops/llm/text_jepa.py`，v0.2.35）

```python
from easymlops.llm.text_jepa import TextJEPAClassification
pipe = TextJEPAClassification(pretrain_epochs=3, epochs=15, lr=1e-2)
pipe.pretrain(corpus)                        # 无标注语料
pipe.fit(labeled_df, text_col="text", y=y)
out = pipe.transform(test_df, text_col="text")   # {'label', 'confidence'}
```

- token 遮蔽 15%（[MASK]，跳过 CLS/SEP/PAD）→ encoder mean-pool →
  predictor 预测 EMA 完整句表征
- 基座 prajjwal1/bert-tiny（4.4M，CPU 可训，需 transformers）
- 实测：语义双向正确（refund 0.843 / logistics 0.527）

## 5. IJEPAClassification / VJEPAClassification — 图像/视频（`easymlops/vision/jepa.py`，v0.2.35）

```python
from easymlops.vision.jepa import IJEPAClassification, VJEPAClassification
ip = IJEPAClassification(pretrain_epochs=60, epochs=30, hidden_dims=(32,))
ip.pretrain(images)                  # (N, H, W, C) 无标注
ip.fit(labeled_images, y=labels)     # 少量标注
out = ip.transform(test_image)       # 单图 (H, W, C) → {'label', 'confidence'}

vp = VJEPAClassification(pretrain_epochs=40, epochs=40)
vp.pretrain(videos)                  # (N, T, H, W, C) 帧序列
vp.fit(labeled_videos, y=labels)
out = vp.transform(test_video)       # (T, H, W, C)
```

- I-JEPA：patch 网格（8×8）随机遮蔽 30%（置 0）→ CNN（GAP4+flatten 保
  空间结构）→ 表征预测
- V-JEPA：随机帧遮蔽（整帧置 0）→ 帧级 CNN + 时序 mean-pool
- **表征塌缩与 VicReg**：遮蔽落在大片背景/常数区域时遮蔽无信息损失，
  predictor 退化恒等映射（feats std<0.05）；`collapse_weight=5.0` 的
  方差正则防住（feats std 0.6+）——**0.5 不够**
- **label 输出是原始标签值**——诊断时勿用字符串 map 比较 int 标签
- 实测：合成数据（条纹方向/移动亮块）train/test acc 1.0

## 6. 验收与依赖

| 变体 | 测试 | 项数 |
|------|------|------|
| TSJEPA | test_ts_jepa.py | 7 |
| TSJEPAClassification | test_ts_jepa_cls.py | 6 |
| TabularJEPA | test_jepa.py | 10 |
| TextJEPA | test_text_jepa.py | 3 |
| I/V-JEPA | test_vision_jepa.py | 8 |

依赖：纯 torch（TextJEPA 需 transformers）；py3.8/py3.10 双环境可跑；
py3.8 无 onnx 时 TabularJEPA 的 ONNX 断言自动 SKIP。
