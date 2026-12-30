# EasyMLOps

[![Python Version](https://img.shields.io/pypi/pyversions/easymlops)](https://pypi.org/project/easymlops/)
[![License](https://img.shields.io/pypi/l/easymlops)](LICENSE)
[![GitHub Stars](https://img.shields.io/github/stars/zhulei227/easymlops?style=social)](https://github.com/zhulei227/easymlops/stargazers)

[English](./README.md) | 中文版

EasyMLOps 是一个高效的机器学习运营框架，通过 Pipeline 方式构建建模任务，支持模型训练、预测、测试、特征存储、监控等功能。通过外套 Flask 或 FastApi 即可直接部署生产环境。

## 目录

- [概述](#概述)
- [特性](#特性)
- [架构](#架构)
- [安装](#安装)
- [快速开始](#快速开始)
- [模块详情](#模块详情)
  - [表格处理 Pipeline](#表格处理-pipeline)
  - [NLP Pipeline](#nlp-pipeline)
  - [时序 Pipeline](#时序-pipeline)
  - [YOLO 视觉](#yolo-视觉)
  - [OCR 模块](#ocr-模块)
  - [AutoML](#automl)
- [核心类参考](#核心类参考)
- [环境依赖](#环境依赖)
- [文档](#文档)
- [许可证](#许可证)

## 概述

EasyMLOps 提供统一的基于 Pipeline 的机器学习工作流架构。通过链式 API 设计，简化了构建、训练、评估和部署 ML 模型的过程。

### 核心概念

- **Pipe**: 处理和转换数据的独立单元
- **Pipeline**: 按顺序处理数据的管道链
- **Parallel**: 并行执行多个管道

## 特性

- 🚀 **统一的 Pipeline 架构** - 简洁的 API 设计，支持链式调用
- 📊 **表格数据处理** - 数据清洗、特征编码、特征降维、特征选择、因子分解机、分类回归
- 📝 **NLP 任务** - 文本清洗、分词、特征提取、文本分类、相似度检索
- 🖼️ **YOLO 视觉任务** - 目标检测、实例分割、图像分类、姿态估计、旋转目标检测
- 🔤 **OCR 文本识别** - 支持 80+ 语言
- 🤖 **AutoML** - 自动化机器学习
- 🩺 **模型诊断** - PSI 漂移监控、概率校准、KS/Lift/评分卡刻度、不平衡重采样、样本加权
- 💾 **模型持久化** - 便捷的模型保存与加载

## 架构

```
easymlops/
├── core/           # 核心 Pipeline 基类
├── table/          # 表格数据处理
│   ├── preprocessing/      # 数据预处理
│   ├── encoding/           # 特征编码
│   ├── classification/     # 分类模型
│   ├── regression/         # 回归模型
│   ├── ensemble/           # 集成方法
│   ├── fm/                 # 因子分解机
│   ├── decomposition/      # 特征降维
│   ├── feature_selection/  # 特征选择
│   ├── strategy/           # 建模策略
│   ├── storage/            # 特征存储
│   ├── utils/              # 工具函数
│   ├── sqls/               # SQL 操作
│   └── perfopt/            # 性能优化
├── nlp/                   # 自然语言处理
│   ├── preprocessing/      # 文本清洗、分词
│   ├── representation/    # 文本向量化 (TFIDF, Word2Vec等)
│   ├── text_classification/ # 文本分类 (CNN, RNN, HAN)
│   ├── text_regression/   # 文本回归
│   └── similarity/         # 相似度检索 (Faiss, ES)
├── ts/                    # 时序数据处理
│   ├── core/              # 核心Pipeline基类
│   ├── statistical/       # 统计模型 (ARIMA, SARIMA, GARCH)
│   ├── deep_learning/     # 深度学习模型 (N-BEATS, N-HiTS, DeepAR, GP)
│   ├── transformer/       # Transformer模型 (TFT, Informer, Autoformer等)
│   ├── state_space/       # 状态空间模型 (DeepState, Mamba, Liquid S4)
│   ├── generative/       # 生成模型 (VAE, Normalizing Flow, Diffusion)
│   └── dnn/               # DNN模型 (CNN时序)
├── yolo/                  # YOLO 视觉任务
│   ├── detection/          # 目标检测
│   ├── segmentation/       # 实例分割
│   ├── classification/     # 图像分类
│   ├── pose/              # 姿态估计
│   └── obb/               # 旋转目标检测
├── ocr/                   # OCR 文本识别
│   └── easyocr/           # EasyOCR 集成
├── automl/                # AutoML
│   ├── llms/              # LLM 集成
│   ├── tools/              # 工具管理器
│   └── sessions/          # 会话管理器
└── storage/               # 存储后端
    └── feature_storage/    # 特征存储
```

## 安装

### 从 PyPI 安装

```bash
pip install easymlops
```

### 从源码安装

```bash
pip install -e .
```

## 快速开始

### 表格数据处理

```python
import pandas as pd
from easymlops import TablePipeLine
from easymlops.table.preprocessing import *
from easymlops.table.encoding import *
from easymlops.table.classification import *
from easymlops.table.ensemble import *

# 加载数据
data = pd.read_csv("./data/demo.csv")
x_train = data[:500]
x_test = data[500:]
y_train = x_train["Survived"]
del x_train["Survived"]
del x_test["Survived"]

# 构建 Pipeline
table = TablePipeLine()
table.pipe(FixInput()) \
  .pipe(FillNa()) \
  .pipe(Parallel([
      OneHotEncoding(cols=["Pclass", "Sex"]),
      LabelEncoding(cols=["Sex", "Pclass"]),
      TargetEncoding(cols=["Name", "Ticket"], y=y_train)
  ])) \
  .pipe(Parallel([
      LGBMClassification(y=y_train, prefix="lgbm"),
      LogisticRegressionClassification(y=y_train, prefix="lr")
  ]))

# 训练和预测
table.fit(x_train)
result = table.transform(x_test)
print(result.head(5))

# 单条预测
table.transform_single(x_test.to_dict("record")[0])
```

## 模块详情

### 表格处理 Pipeline

表格处理是核心模块，用于表格数据的处理和建模。

#### 1. 预处理 (`easymlops.table.preprocessing`)

| 类名 | 说明 |
|------|------|
| **PreprocessBase** | 所有预处理管道的基类 |
| **FixInput** | 确保输入为 DataFrame 格式 |
| **ReName** | 重命名列 |
| **DropCols** | 删除指定列 |
| **SelectCols** | 选择特定列 |
| **DoNoThing** | 无操作直通 |

#### 2. 单变量操作 (`easymlops.table.preprocessing.onevar_operation`)

| 类名 | 说明 |
|------|------|
| **Replace** | 替换列中的值 |
| **ClipString** | 裁剪字符串值 |
| **FillNa** | 填充缺失值 |
| **IsNull** | 标记空值 |
| **IsNotNull** | 标记非空值 |
| **TransToCategory** | 转换为类别类型 |
| **TransToFloat** | 转换为浮点类型 |
| **TransToInt** | 转换为整数类型 |
| **TransToLower** | 转换为小写 |
| **TransToUpper** | 转换为大写 |
| **Abs** | 绝对值 |
| **MapValues** | 使用字典映射值 |
| **Clip** | 裁剪值到范围 |
| **MinMaxScaler** | 最小最大归一化 |
| **Normalizer** | L1/L2 归一化 |
| **Bins** | 离散化连续值 |
| **Tanh** | 双曲正切激活函数 |
| **Relu** | 线性整流函数 |
| **Sigmoid** | Sigmoid 激活函数 |
| **Swish** | Swish 激活函数 |
| **DateMonthInfo** | 从日期提取月份 |
| **DateHourInfo** | 从日期提取小时 |
| **DateMinuteInfo** | 从日期提取分钟 |
| **DateTotalMinuteInfo** | 从日期提取总分钟数 |

#### 3. 双变量操作 (`easymlops.table.preprocessing.bivar_operation`)

| 类名 | 说明 |
|------|------|
| **Add** | 两列相加 |
| **Sub** | 两列相减 |
| **Mul** | 两列相乘 |
| **Div** | 两列相除 |
| **Mod** | 取模运算 |
| **Power** | 幂运算 |
| **Greater** | 大于比较 |
| **Less** | 小于比较 |
| **Equal** | 相等比较 |
| **And** | 逻辑与 |
| **Or** | 逻辑或 |

#### 4. 多变量操作 (`easymlops.table.preprocessing.mulvar_operation`)

| 类名 | 说明 |
|------|------|
| **AddMulti** | 多列相加 |
| **MulMulti** | 多列相乘 |
| **ConcatStr** | 字符串拼接 |
| **Coalesce** | 返回第一个非空值 |

#### 5. 特征编码 (`easymlops.table.encoding`)

| 类名 | 说明 |
|------|------|
| **EncodingBase** | 编码基类 |
| **LabelEncoding** | 标签编码 |
| **OneHotEncoding** | 独热编码 |
| **TargetEncoding** | 目标编码（带平滑） |
| **CountEncoding** | 计数频率编码 |
| **WOEEncoding** | 证据权重编码 |
| **LGBMLeafEncoder** | LightGBM 叶子节点编码 |

#### 6. 分类模型 (`easymlops.table.classification`)

| 类名 | 说明 |
|------|------|
| **ClassificationBase** | 分类器基类 |
| **LGBMClassification** | LightGBM 分类器 |
| **LogisticRegressionClassification** | 逻辑回归 |
| **SVMClassification** | 支持向量机 |
| **DecisionTreeClassification** | 决策树 |
| **RandomForestClassification** | 随机森林 |
| **KNeighborsClassification** | K近邻 |
| **GaussianNBClassification** | 高斯朴素贝叶斯 |
| **MultinomialNBClassification** | 多项式朴素贝叶斯 |
| **BernoulliNBClassification** | 伯努利朴素贝叶斯 |

#### 7. 回归模型 (`easymlops.table.regression`)

| 类名 | 说明 |
|------|------|
| **RegressionBase** | 回归器基类 |
| **LGBMRegression** | LightGBM 回归器 |
| **LinearRegression** | 线性回归 |
| **SVMRegression** | 支持向量回归 |
| **DecisionTreeRegression** | 决策树回归 |
| **RandomForestRegression** | 随机森林回归 |
| **KNeighborsRegression** | K近邻回归 |
| **RidgeRegression** | 岭回归 |
| **LassoRegression** | Lasso 回归 |
| **ElasticNetRegression** | 弹性网络回归 |

#### 8. 因子分解机 (`easymlops.table.fm`)

| 类名 | 说明 |
|------|------|
| **FMBase** | FM 模型基类 |
| **FMClassification** | FM 分类 |
| **FMRegression** | FM 回归 |
| **FFMClassification** | 域感知 FM 分类 |
| **FFMRegression** | 域感知 FM 回归 |
| **DeepFMClassification** | DeepFM 分类 |
| **DeepFMRegression** | DeepFM 回归 |

#### 9. 集成方法 (`easymlops.table.ensemble`)

| 类名 | 说明 |
|------|------|
| **Parallel** | 并行运行多个管道 |
| **SeedAveraging** | 同构模型多种子训练并平均预测（v0.2.5） |
| **PseudoLabelPipe** | 伪标签半监督（v0.2.5） |

#### 9.x 表格特征工程与后处理 (`features` / `postprocess` / `text_features` / `tuner` / `nn`，v0.2.5/0.2.6 新增)

| 类名 | 说明 |
|------|------|
| **GroupAggregateFeatures** | 按 key 列 groupby 聚合统计回填到行 |
| **ClusterFeatures** | KMeans 簇编号 + 距离特征 |
| **QuantileClip / LogTransform / SqrtTransform** | 分位数截断 / log1p / 平方根变换 |
| **CountEncoding / CategoryCross** | 频次编码 / 类别×类别交叉列 |
| **CorrFilter / NullImportanceFilter / RFEFilter** | 高相关去重 / 空重要性筛选 / 递归消除 |
| **TextTfidfSvd** | 文本列 → TF-IDF → SVD 压缩特征 |
| **OptunaTuner** | Optuna 贝叶斯超参搜索（需 optuna） |
| **PredictionPostProcess** | 预测列 clip/round/二值化/自定义映射 |
| **TabularMLPClassification / TabularMLPRegression** | 表格 MLP（数值标准化 + 类别 Embedding，需 torch） |
| **TargetEncoding 增强** | `smoothing_k` 标准平滑 + `fit_transform_oof` 折外编码防泄漏 |
| **StackingClassification** | 分类 OOF 堆叠（v0.2.7） |
| **DistillationPipe** | 知识蒸馏：教师软标签 + alpha/temperature 训练学生 TabularMLP（v0.2.7） |
| **TextStatsFeatures / AnomalyScoreFeatures** | 文本统计特征 / IsolationForest 异常分数（v0.2.7） |
| **group_kfold_eval** | GroupKFold 分组防泄漏 CV 评估（v0.2.7，`easymlops.table.validation`） |
| **AugmentationPipe** | 训练集增强后训练：smote/oversample/mixup/gaussian（v0.2.10） |
| **HillClimbingStackingClassification** | 分类爬山堆叠：逐类 StratifiedKFold+AUC 贪心加权（v0.2.10） |
| **TabNetClassification / TabNetRegression** | TabNet 风格：sparsemax 特征选择 + 多步决策（v0.2.11，需 torch） |
| **TextEmbeddingPipe** | 文本语义嵌入：预训练句向量特征（v0.2.16，需 transformers），英文 384 维 / 中文 512 维 + L2 归一化，双模型语义一致性实测 |
| **AdversarialValidationPipe** | 对抗验证：训练/测试分布偏移诊断 + 来源概率特征（v0.2.17） |
| **MultiSeedAveragingPipe** | 多种子平均集成：方差缩减（v0.2.17） |
| **PolynomialInteractionPipe** | 数值列多项式交互特征（v0.2.17） |
| **ThresholdOptimization** | 二分类 F1 最优阈值搜索后处理（v0.2.17） |
| **audit_leakage** | 数据泄漏审计：目标泄漏/分布漂移/时间乱序/重复行四类检查（v0.2.18） |
| **WaveletFeaturePipe** | 时序滚动窗小波分解能量特征（v0.2.18，需 PyWavelets） |
| **ModelRegistry** | 模型注册表：版本自增注册 / production 指标门禁 / 一键回滚（v0.2.21，`easymlops.core.registry`） |
| **DriftMonitor** | 线上漂移监控闭环：对抗验证 + 列级漂移 + 质量门禁 → tracker 告警（v0.2.21，`easymlops.core.monitor`，与 DriftMonitorPipe 逐列 PSI 互补） |
| **XGBClassification / XGBRegression** | XGBoost 分类回归（v0.2.21，sklearn API） |
| **CatBoostClassification / CatBoostRegression** | CatBoost 分类回归（v0.2.21，sklearn API），与 LGBM 三引擎 stacking |
| **ConformalPrediction** | 保形预测区间：分布无关覆盖率保证（v0.2.21，实测 alpha=0.1 覆盖 0.896） |
| **TabularMLP.export_onnx** | torch 表格模型 → ONNX 导出（v0.2.21，onnxruntime 与 torch 一致性实测 6e-08） |
| **export_decision_onnx** | 决策模型本体 → ONNX 导出（v0.2.21，`easymlops.llm.export`，logits/act 一致性实测 6.7e-06） |
| **TSJEPA** | 时序 JEPA 自监督预训练 + forecast（v0.2.31，表征空间遮蔽预测 + EMA target encoder，零新依赖；v0.2.36 增半监督两步 API） |
| **TabularJEPA** | 表格 JEPA 自监督预训练 + 微调（v0.2.32，列遮蔽表征预测 + 线性探测，继承 export_onnx；v0.2.33 增半监督两步 API `pretrain`→`fit`） |
| **TextJEPA** | 文本 JEPA 句子分类（v0.2.35，token 遮蔽表征预测 + EMA target，bert-tiny CPU 可训） |
| **I-JEPA / V-JEPA** | 图像/视频 JEPA 自监督预训练 + 分类（v0.2.35，`easymlops.vision.jepa`，patch/帧遮蔽 + VicReg 方差正则防塌缩，零新依赖） |
| **TabPFN** | 表格基础模型零训练推理（v0.2.37，`easymlops.table.tabpfn`，小表格 SOTA，auc 0.967 超 MLP 0.874） |
| **Chronos** | 时序基础模型 zero-shot forecast（v0.2.38，`easymlops.ts.chronos`，免训练冷启动，与 TSJEPA 训练式互补） |
| **ACI 保形区间** | 时序自适应保形预测区间（v0.2.40，`easymlops.ts.aci`，漂移下在线更新失败率，Gibbs & Candès 2021） |
| **audit_labels** | 标签错误检测（v0.2.41，`easymlops.table.validation`，cleanlab 思路 K 折 OOF 自置信，注入 12% 错标召回 0.944） |
| **SHAP 可解释性** | 三引擎原生 TreeSHAP 接口（v0.2.42，`easymlops.table.explain`，零新依赖，特征贡献排序） |
| **Chronos** | 时序基础模型 zero-shot forecast（v0.2.38，`easymlops.ts.chronos`，免训练冷启动，与 TSJEPA 训练式互补） |
| **TabPFN** | 表格基础模型零训练推理（v0.2.37，`easymlops.table.tabpfn`，小表格 SOTA，auc 0.967 超 MLP 0.874） |

> 以上均源自 kaggle_solutions 离线语料的高频优胜技术挖掘，端到端示例见
> `docs/table_pipes_demo.ipynb`，验收测试见 `tests/test_*_pipes.py`。

#### 9.y 时序频谱特征 (`easymlops.ts.features`，v0.2.10/0.2.12 新增)

| 类名 | 说明 |
|------|------|
| **FFTSpectralFeature** | 滚动窗 FFT 频谱特征（power/domfreq/top-k 幅值），周期/振荡检测，组内因果 |

#### 9.z OCR 五引擎 (`easymlops.ocr`，v0.2.9/0.2.10 新增)

| 类名 | 说明 |
|------|------|
| **RapidOCRText** | 轻量生产级文本识别（PaddleOCR 模型 ONNX 化，CPU 20-50ms，无框架依赖） |
| **PaddleOCRText** | PP-OCR 官方 SOTA 文本识别（需 paddlepaddle） |
| **PaddleOCRStructure** | 版面分析 + 表格 HTML 解析 + `to_markdown` 阅读顺序转换 |
| **VLDocumentParser** | VLM 适配器：OpenAI 兼容视觉模型 API → Markdown（注意幻觉风险） |
| **EasyOCRText** | 原型级（80+ 语言） |

#### 9.w Spark 分布式与远程存储 (v0.2.9 新增)

- **`transform_spark`**：`TablePipeLine` 与任意单 pipe 均支持 pyspark 分布式变换
  （`mapInPandas` 分区计算，结果与本地 `transform`/`transform_single` 一致；仅行级
  变换 pipe 支持，TS 窗口类显式拒绝）
- **HDFS 模型文件**：全部 `save/load` 走统一存储层（`easymlops/core/storage.py`），
  `pipe.load("webhdfs://user@nn:9870/models/x.pkl")` 透明读写（本地路径行为不变）

#### 9.v 类 Jev 决策模型与 LoRA 微调 (`easymlops.llm`，v0.2.12 新增)

| 类名 | 说明 |
|------|------|
| **DecisionModelPipe** | 类 Jev 决策模型 pipe：state + typed questions(choice/score/noul) → 校准概率，单次前向非自回归；后端 laya(本地)/service(Jev 兼容 HTTP) |
| **LoRAFineTuner** | LoRA/QLoRA 微调：`auto_adapt()` 自动推断 target_modules，`train_sft`/`train_decision`/`load_adapter`/`merge_and_export` |
| **DecisionModelServer** | 服务化部署模板：决策管道一键暴露为 Jev 兼容 HTTP `/v1/systemone`（默认+动态题目），与 service 后端客户端对偶互调 |
| **DecisionModelEvaluator / TemperatureCalibrator** | 决策模型评估（choice 准确率/noul AUC/score MAE + ECE 校准误差 + 置信度分桶）与温度缩放校准（T>1 降自信） |
| **DecisionSampleGenerator** | 带标签表格 → Jev 契约微调样本（criteria 数据派生，split 可复现） |

> 生态：Jev/OneJev/Jeff/Laya（<1B 决策模型，毫秒级单次前向）；完整链路
> `generate → split → train_decision → load_adapter`；laya 真实推理需 py3.9+。

#### 10. 特征降维 (`easymlops.table.decomposition`)

| 类名 | 说明 |
|------|------|
| **Decomposition** | 降维基类 |
| **PCADecomposition** | 主成分分析 |
| **NMFDecomposition** | 非负矩阵分解 |
| **KernelPCADecomposition** | 核PCA |
| **FastICADecomposition** | 快速独立成分分析 |
| **DictionaryLearningDecomposition** | 字典学习 |
| **MiniBatchDictionaryLearningDecomposition** | 迷你批字典学习 |
| **LDADecomposition** | 潜在狄利克雷分配 |
| **TSNEDecomposition** | t-SNE |
| **MDSDecomposition** | 多维缩放 |
| **IsomapDecomposition** | Isomap |
| **SpectralEmbeddingDecomposition** | 谱嵌入 |
| **LocallyLinearEmbeddingDecomposition** | 局部线性嵌入 |
| **TCADecomposition** | 迁移成分分析 |

#### 11. 特征选择 (`easymlops.table.feature_selection`)

| 类名 | 说明 |
|------|------|
| **FilterBase** | 过滤法特征选择基类 |
| **MissRateFilter** | 按缺失率过滤 |
| **VarianceFilter** | 按方差过滤 |
| **PersonCorrFilter** | 按皮尔逊相关系数过滤 |
| **Chi2Filter** | 按卡方检验过滤 |
| **PValueFilter** | 按p值过滤 |
| **MutualInfoFilter** | 按互信息过滤 |
| **IVFilter** | 按信息价值过滤 |
| **PSIFilter** | 按群体稳定性指数过滤 |
| **EmbedBase** | 嵌入法特征选择基类 |
| **LREmbed** | 基于逻辑回归的特征重要性 |
| **LGBMEmbed** | 基于LightGBM的特征重要性 |

#### 12. 评估与诊断指标 (`easymlops.table.utils`)

| 函数 | 说明 |
|------|------|
| calc_precision_recall_at_thresholds | 计算不同阈值下的精确率/召回率 |
| calc_precision_recall_at_quantiles | 计算不同分位数的精确率/召回率 |
| plot_pr_curve | 绘制精确率-召回率曲线 |
| calc_roc_at_thresholds | 计算不同阈值下的 ROC 指标 |
| plot_roc_curve | 绘制 ROC 曲线并计算 AUC |
| calc_psi | 两个分布间的 PSI（群体稳定性指数） |
| calc_ks | KS 统计量及对应分数阈值 |
| calc_lift | 按分数分箱的 Lift/增益表 |
| prob2score | 概率转评分卡刻度（base_score/PDO） |
| resample | 类不平衡重采样（过采样/欠采样/SMOTE） |

#### 13. SQL 操作 (`easymlops.table.sqls`)

| 类名 | 说明 |
|------|------|
| **SQL** | 在 DataFrame 上执行 SQL 查询 |

#### 14. 性能优化 (`easymlops.table.perfopt`)

| 类名 | 说明 |
|------|------|
| **ReduceMemUsage** | 减少 DataFrame 内存占用 |
| **Dense2Sparse** | 将密集型 DataFrame 转换为稀疏格式 |

#### 15. 概率校准 (`easymlops.table.calibration`)

| 类名 | 说明 |
|------|------|
| **IsotonicCalibrationPipe** | 基于保序回归的概率校准（按类别列 one-vs-rest 逐类校准） |

```python
from easymlops.table.calibration import IsotonicCalibrationPipe

# 推荐（无偏）：先拟合主 pipeline，再在验证集预测上拟合校准并 append
table.fit(x_train)
calib = IsotonicCalibrationPipe(y=y_val, cols=[1])
calib.fit(table.transform(x_val))
table.pipe(calib)   # append 后 save/load/transform 均正常
```

#### 16. 漂移监控 (`easymlops.table.drift`)

| 类名 | 说明 |
|------|------|
| **DriftMonitorPipe** | 透传式逐列 PSI 漂移监控（`last_psi_report_` / `last_drift_cols_`） |

```python
from easymlops.table.drift import DriftMonitorPipe

table.pipe(DriftMonitorPipe(psi_threshold=0.25))   # 透传，也可作为 branch pipe 挂载
table.fit(x_train)
table.transform(x_online)
print(table.models[1].last_psi_report_)            # {列名: PSI值}
```

> 说明：`LGBMClassification` / `LGBMRegression` 支持 `weight=` 样本权重；
> `easymlops.table.utils.resample(x, y, method=...)` 返回行对齐的 (x, y)，
> 用于**构建 pipeline 之前**的样本再平衡。

### NLP Pipeline

NLP Pipeline 用于处理自然语言处理任务。

#### 1. 预处理 (`easymlops.nlp.preprocessing`)

| 类名 | 说明 |
|------|------|
| **PreprocessBase** | NLP 预处理基类 |
| **Lower** | 转换为小写 |
| **Upper** | 转换为大写 |
| **RemoveDigits** | 移除数字 |
| **ReplaceDigits** | 替换数字为标记 |
| **RemovePunctuation** | 移除标点符号 |
| **ReplacePunctuation** | 替换标点符号 |
| **Replace** | 替换指定字符 |
| **RemoveWhitespace** | 移除空白字符 |
| **ExpandWhitespace** | 展开空白字符 |
| **RemoveStopWords** | 移除停用词 |
| **ExtractKeyWords** | 提取关键词 |
| **AppendKeyWords** | 追加关键词 |
| **ExtractChineseWords** | 提取中文词语 |
| **ExtractNGramWords** | 提取 n-gram 词 |
| **ExtractJieBaWords** | 使用 jieba 提取词语 |
| **VocabIndex** | 将词语转换为词汇索引 |
| **ExtractJieBaWordsWithSentSplit** | 分句后提取词语 |
| **VocabIndexWithSentSplit** | 分句后转换为词汇索引 |

#### 2. 表示 (`easymlops.nlp.representation`)

| 类名 | 说明 |
|------|------|
| **RepresentationBase** | 文本表示基类 |
| **BagOfWords** | 词袋模型 |
| **TFIDF** | TF-IDF 向量化 |
| **LdaTopicModel** | LDA 主题模型 |
| **LsiTopicModel** | LSI 主题模型 |
| **Word2VecModel** | Word2Vec 词嵌入 |
| **Doc2VecModel** | Doc2Vec 词嵌入 |
| **FastTextModel** | FastText 词嵌入 |

#### 3. 文本分类 (`easymlops.nlp.text_classification`)

| 类名 | 说明 |
|------|------|
| **TextClassificationBase** | 文本分类基类 |
| **TextCNNClassification** | TextCNN 分类器 |
| **TextRNNClassification** | TextRNN 分类器 |
| **HANClassification** | 层次注意力网络 |

#### 4. 文本回归 (`easymlops.nlp.text_regression`)

| 类名 | 说明 |
|------|------|
| **TextRegressionBase** | 文本回归基类 |
| **TextCNNRegression** | TextCNN 回归器 |

#### 5. 相似度检索 (`easymlops.nlp.similarity`)

| 类名 | 说明 |
|------|------|
| **ElasticSearchSimilarity** | ElasticSearch 相似度检索 |
| **FaissSimilarity** | Faiss 相似度检索 |

### 时序 Pipeline

时序 Pipeline 用于处理时间序列预测任务, 全面支持面板(多实体)数据: 预处理/特征/统计模型均提供 `group_cols`(分组) 与 `time_col`(组内时间排序) 能力, 批量 transform 为纯函数, 单条 `transform_single` 流式演进且口径一致。

#### 核心类 (`easymlops.ts.core`)

| 类名 | 说明 |
|------|------|
| **TSPipeLine** | 时序 Pipeline(支持 Parallel 并行分支) |
| **TSPipeObjectBase** | 时序管道基类 |
| **GroupTSBase** | 分组时序操作基类(组内排序/组键/写回) |
| **GroupForecast** | 分组预测包装器: 把任意单序列预测模型扩展为每组独立拟合(深度模型面板数据的推荐方案) |

#### 分组预处理与特征 (`easymlops.ts.preprocessing` / `easymlops.ts.features`)

| 类名 | 说明 |
|------|------|
| **TSDiff / TSPctChange / TSLogReturn** | 可逆变化量(差分/百分比/对数收益), 组边界 seed 还原 |
| **TSBoxCox** | Box-Cox/Yeo-Johnson 幂变换(可逆, lambda 随 save/load 持久化) |
| **TSZScoreScaler / TSMinMaxScaler** | 可逆标准化(全局/分组) |
| **TSFillNa** | 时序感知缺失填充(ffill/linear/value, 组内不跨组) |
| **TimeResample / TimeGapsFill** | 重采样与时间网格补齐 |
| **LagFeature / RollingFeature / EWMAFeature / ExpandingFeature** | 滞后/滚动/指数加权/累积特征 |
| **SeasonalMean / MovingAverageTrend / FourierFeature / STLDecompose** | 季节项/趋势/傅里叶/STL 分解 |
| **RollingCorrCov** | 双列滚动相关/协方差 |

> 工具 (`easymlops.ts.utils`): `split_time_series`(防泄漏切分)、`walk_forward_eval`(滚动回测)、`calc_adf/kpss/acf_pacf`(平稳性与自相关)、`calc_mape/smape/mase`、`calc_sample_entropy/calc_hurst`。

#### DNN 模型 (`easymlops.ts.dnn`)

| 类名 | 说明 |
|------|------|
| **TSCNNRegression** | 时序 CNN 回归 |

#### 统计模型 (`easymlops.ts.statistical`)

| 类名 | 说明 |
|------|------|
| **ArimaRegression** | ARIMA 时间序列预测 |
| **SarimaRegression** | SARIMA 季节性时间序列预测 |
| **ArimaxRegression** | ARIMAX 带外生变量的时间序列预测 |
| **SarimaxRegression** | SARIMAX 带外生变量的季节性预测 |
| **GarchRegression** | GARCH 波动率模型 |

#### 深度学习模型 (`easymlops.ts.deep_learning`)

| 类名 | 说明 |
|------|------|
| **NBeatsRegression** | N-BEATS 时间序列预测 |
| **NHiTSRegression** | N-HiTS 时间序列预测 |
| **DeepARRegression** | DeepAR 时间序列预测 |
| **GPRegression** | 高斯过程时间序列预测 |

#### Transformer模型 (`easymlops.ts.transformer`)

| 类名 | 说明 |
|------|------|
| **TFTRegression** | Temporal Fusion Transformer |
| **InformerRegression** | Informer 时间序列预测 |
| **AutoformerRegression** | Autoformer 时间序列预测 |
| **FEDformerRegression** | FEDformer 时间序列预测 |
| **PatchTSTRegression** | PatchTST 时间序列预测 |
| **TimesNetRegression** | TimesNet 时间序列预测 |
| **iTransformerRegression** | iTransformer 时间序列预测 |

#### 状态空间模型 (`easymlops.ts.state_space`)

| 类名 | 说明 |
|------|------|
| **DeepStateRegression** | Deep State 时间序列预测 |
| **MambaRegression** | Mamba 状态空间时间序列预测 |
| **LiquidS4Regression** | Liquid S4 状态空间时间序列预测 |

#### 生成模型 (`easymlops.ts.generative`)

| 类名 | 说明 |
|------|------|
| **VAERegression** | VAE 变分自编码器时间序列预测 |
| **NormalizingFlowRegression** | Normalizing Flow 时间序列预测 |
| **DiffusionRegression** | Diffusion 时间序列预测 |

> 预测类模型 fit 后 `save/load` 会持久化拟合结果(统计模型存模型对象, torch 深度模型存 state_dict), load 后无需重新 fit 即可预测; 深度模型面板数据用 `GroupForecast` 包装。

#### 分组面板示例

```python
from easymlops import TSPipeLine
from easymlops.ts.statistical import ArimaRegression
from easymlops.ts.core.group_forecast import GroupForecast
from easymlops.ts.utils import split_time_series

# 防泄漏切分(组内按时间, 同一实体不跨边界)
train, test = split_time_series(data, time_col="date", group_cols=["group"], test_size=0.3)

# 分组 ARIMA: 每个实体独立拟合, forecast 延续各自序列
arima = ArimaRegression(input_cols=["value"], p=1, d=1, q=1,
                        group_cols=["group"], time_col="date")
arima.fit(train)
pred = arima.transform(test)          # 追加 arima_predict 列, 行数守恒

# 分组深度模型: GroupForecast 包装(每组一份独立模型副本)
from easymlops.ts.transformer.transformer import TFTRegression
gf = GroupForecast(model=TFTRegression(input_cols=["value"], time_period=30,
                                       forecast_horizon=7, epochs=5),
                   group_cols=["group"], time_col="date")
gf.fit(train)
out = gf.transform(test)              # 追加 tft_predict 列
gf.save("gf.pkl")                     # 各组模型权重随参数持久化

# 单条推理(按记录组键分发)
gf.transform_single(dict(test.iloc[0]))
```

#### 测试门禁

```bash
python tests/test_ts_all.py   # 11 个套件全量验收, 任一失败退出码为 1, 可直接接入 CI
```

端到端示例见 `docs/ts_end2end_demo.ipynb`。

### YOLO 视觉

YOLO 模块提供计算机视觉能力。

#### 视觉任务 (`easymlops.yolo`)

| 类名 | 说明 |
|------|------|
| **YOLODetection** | 目标检测 |
| **YOLOSegmentation** | 实例分割 |
| **YOLOClassification** | 图像分类 |
| **YOLOPose** | 姿态估计 |
| **YOLOOBB** | 旋转目标检测 |

#### 训练 (`easymlops.yolo.train`)

| 类名 | 说明 |
|------|------|
| **YOLOTrain** | YOLO 模型训练 |

### OCR 模块

OCR 模块提供光学字符识别功能。

#### OCR 类 (`easymlops.ocr`)

| 类名 | 说明 |
|------|------|
| **EasyOCRText** | EasyOCR 文本识别 |
| **OCRPipeLine** | OCR Pipeline |

### AutoML

AutoML 模块提供自动化机器学习能力。

#### 核心类 (`easymlops.automl`)

| 类名 | 说明 |
|------|------|
| **AutoMLTab** | AutoML 表格数据处理 |
| **AutoML** | AutoML 主类 |

#### LLM 集成 (`easymlops.automl.llms`)

| 类名 | 说明 |
|------|------|
| **LLM** | LLM 基类 |
| **OllamaLLM** | Ollama LLM 集成 |
| **SparkLLM** | Spark LLM 集成 |
| **ZhiPuLLM** | 智谱 LLM 集成 |
| **KimiLLM** | Kimi LLM 集成 |

#### 工具 (`easymlops.automl.tools`)

| 类名 | 说明 |
|------|------|
| **LLMToolManager** | LLM 工具管理器 |

#### 会话 (`easymlops.automl.sessions`)

| 类名 | 说明 |
|------|------|
| **LLMSessionManager** | LLM 会话管理器 |

## 高级用法示例

### 因子分解机 (FM/FFM/DeepFM)

```python
from easymlops.table.fm import FMClassification, DeepFMClassification

# FM 分类
fm = FMClassification(
    y=label,
    cols=["feature1", "feature2", "feature3"],
    field_dims=[5, 10, 8],
    embed_dim=8,
    epochs=10
)
pipeline = TablePipeLine().pipe(fm)
pipeline.fit(df).transform(df)

# DeepFM 分类
deepfm = DeepFMClassification(
    y=label,
    cols=["feature1", "feature2", "feature3"],
    field_dims=[5, 10, 8],
    embed_dim=8,
    hidden_layers=[64, 32],
    epochs=10
)
```

### LightGBM 叶子节点编码

```python
from easymlops.table.encoding import LGBMLeafEncoder

encoder = LGBMLeafEncoder(y=label, n_estimators=10, max_depth=5)
pipeline = TablePipeLine().pipe(encoder)
pipeline.fit(df)
result = pipeline.transform(df)

# 获取叶子节点描述
descriptions = encoder.describe()
```

### 评估指标

```python
from easymlops.table.utils import (
    calc_precision_recall_at_thresholds,
    plot_pr_curve,
    calc_roc_at_thresholds,
    plot_roc_curve
)

# P-R 曲线
result = calc_precision_recall_at_thresholds(y_true, y_pred, bins=10)
plot_pr_curve(y_true, y_preds_dict, save_path="pr_curve.png")

# ROC 曲线
result = calc_roc_at_thresholds(y_true, y_pred, bins=10)
plot_roc_curve(y_true, y_preds_dict, save_path="roc_curve.png")
```

### NLP 文本处理

```python
from easymlops import NLPPipeline
from easymlops.nlp.preprocessing import *
from easymlops.nlp.representation import *

nlp = NLPPipeline()
nlp.pipe(FixInput()) \
  .pipe(FillNa()) \
  .pipe(SelectCols(cols=["Name"])) \
  .pipe(ReplaceDigits()) \
  .pipe(RemovePunctuation()) \
  .pipe(Word2VecModel(embedding_size=4))

nlp.fit(x_train)
result = nlp.transform(x_test)
```

### YOLO 视觉任务

```python
from easymlops.yolo.detection import YOLODetection
from easymlops.yolo.segmentation import YOLOSegmentation
from easymlops.yolo.classification import YOLOClassification
from easymlops.yolo.pose import YOLOPose
from easymlops.yolo.obb import YOLOOBB

# 目标检测
pipe = YOLODetection(model_name="yolo11n", device="cpu")

# 实例分割
pipe = YOLOSegmentation(model_name="yolo11n-seg")

# 图像分类
pipe = YOLOClassification(model_name="yolo11n-cls", imgsz=224)

# 姿态估计
pipe = YOLOPose(model_name="yolo11n-pose")

# 旋转目标检测
pipe = YOLOOBB(model_name="yolo11n-obb")

# 训练和预测
df = pd.DataFrame({"image_path": ["path/to/image.jpg"]})
result = pipe.fit(df).transform(df)
```

### OCR 文本识别

```python
from easymlops.ocr import EasyOCRText

df = pd.DataFrame({"image_path": ["path/to/image.jpg"]})
pipe = EasyOCRText(lang="en", gpu=False)
result = pipe.fit(df).transform(df)
```

## 核心类参考

### Pipeline 基类

| 类名 | 说明 |
|------|------|
| **PipeObjectBase** | 所有管道对象的基类 |
| **TablePipeObjectBase** | 表格管道的基类 |
| **NLPPipeObjectBase** | NLP 管道的基类 |
| **TSPipeObjectBase** | 时序管道的基类 |

### 模型持久化

所有模型都支持保存/加载功能：

```python
# 保存模型
pipeline.save("./model.pkl")

# 加载模型
pipeline = TablePipeLine.load("./model.pkl")
```

## 环境依赖

### YOLO 视觉任务

```bash
pip install ultralytics-opencv-headless
# 或
pip install numpy>=1.24.4,<2 torch>=1.12.0 torchvision>=0.13.0 ultralytics
```

### OCR 文本识别

```bash
pip install easyocr
pip install "numpy<2" "Pillow<10" "torch>=1.12.0" "torchvision>=0.13.0"
```

## 文档

详细使用说明请参考 [skills](./skills) 目录下的文档：

- [SKILL.md](./skills/SKILL.md) - 主文档
- [01_table.md](./skills/docs/01_table.md) - Table 数据处理
- [02_nlp.md](./skills/docs/02_nlp.md) - NLP 任务
- [03_timeseries.md](./skills/docs/03_timeseries.md) - 时序任务
- [04_pipeline.md](./skills/docs/04_pipeline.md) - Pipeline 操作
- [05_persistence.md](./skills/docs/05_persistence.md) - 模型持久化
- [06_deploy.md](./skills/docs/06_deploy.md) - 生产部署
- [07_storage.md](./skills/docs/07_storage.md) - 特征存储
- [08_automl.md](./skills/docs/08_automl.md) - AutoML
- [09_cheatsheet.md](./skills/docs/09_cheatsheet.md) - 常用类速查表
- [10_example.md](./skills/docs/10_example.md) - 完整示例
- [11_yolo.md](./skills/docs/11_yolo.md) - YOLO 视觉任务
- [12_ocr.md](./skills/docs/12_ocr.md) - OCR 文本识别

## 许可证

本项目基于 MIT 许可证 - 详见 [LICENSE](LICENSE) 文件
