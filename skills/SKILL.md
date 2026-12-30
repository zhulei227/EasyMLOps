---
name: easymlops
description: "This skill should be used when building machine learning modeling tasks with the EasyMLOps framework (pip install easymlops), including business task playbooks. Covers Pipeline-based table data modeling (cleaning, encoding, feature selection, decomposition, FM/DeepFM, classification/regression), NLP tasks, time series, YOLO vision, OCR, AutoML, model persistence, and FastAPI deployment. Business playbooks with iterative optimization workflows: 核保风控 underwriting, 理赔风控 claims risk/fraud, 反欺诈反洗钱 anti-fraud/AML, 易续保 renewal, 客户流失 churn, 推荐系统/交叉销售 recommendation/cross-sell CTR, 催收评分 collection, 营销响应 marketing uplift, 车险定价/赔付金额/医疗费用预测 pricing, 保费收入/赔付率/需求销量时序预测 forecasting. Triggers include EasyMLOps, TablePipeLine, FM, WOE, IV, 核保, 理赔, 续保, 流失, 反欺诈, 推荐系统, 特征工程, 模型部署."
---

# EasyMLOps 机器学习 Pipeline 框架

EasyMLOps 是一个基于 Pipeline 模式构建的机器学习建模任务框架，提供从数据处理、特征工程、模型训练到生产部署的完整流程支持。只依赖 `pip install easymlops` 即可使用核心表格功能；视觉/OCR 任务需要额外依赖（见下文）。

## 核心模块导入

```python
from easymlops import TablePipeLine, NLPPipeline, TSPipeLine
from easymlops.yolo import YOLOPipeline
from easymlops.ocr import OCRPipeLine
```

## 主要功能模块

| 模块 | 说明 |
|------|------|
| **TablePipeLine** | 表格数据处理：数据清洗、特征编码、特征降维、特征选择、**因子分解机(FM/FFM/DeepFM)**、分类回归、Stacking |
| **NLPPipeline** | NLP任务：文本清洗、分词、特征提取、文本分类、相似度检索 |
| **TSPipeLine** | 时序任务：时间序列处理、DNN模型 |
| **YOLOPipeline** | 视觉任务：目标检测、实例分割、图像分类、姿态估计、旋转目标检测 |
| **OCRPipeLine** | OCR任务：文本检测与识别，支持80+语言 |
| **AutoML** | 自动化机器学习（含 LLM 集成） |

## 典型工作流程

1. 数据输入 → `FixInput()` 确保输入为 DataFrame 格式
2. 预处理 → `FillNa()`、列选择/重命名、类型转换
3. 特征工程 → 用 `Parallel([...])` 并行执行多种编码，多路结果自动横向拼接
4. 模型训练 → `pipeline.fit(x_train)`，模型 pipe 需传入 `y=y_train` 或 `label=...`
5. 预测/评估 → `transform` / `transform_single`（单条预测），配合 PR/ROC 曲线评估
6. 持久化 → `pipeline.save("./model.pkl")` / `TablePipeLine.load("./model.pkl")`
7. 部署 → 用 Flask/FastAPI 封装 `transform_single` 实现服务化上线
8. 特征存储与监控 → 通过 storage 模块存储特征

## 最小示例（表格分类）

```python
import pandas as pd
from easymlops import TablePipeLine
from easymlops.table.preprocessing import *
from easymlops.table.encoding import *
from easymlops.table.classification import *
from easymlops.table.ensemble import Parallel

data = pd.read_csv("./data/demo.csv")
x_train, x_test = data[:500], data[500:]
y_train = x_train["Survived"]
del x_train["Survived"]; del x_test["Survived"]

table = TablePipeLine()
table.pipe(FixInput()) \
  .pipe(FillNa()) \
  .pipe(Parallel([
      OneHotEncoding(cols=["Pclass", "Sex"]),
      TargetEncoding(cols=["Name", "Ticket"], y=y_train)
  ])) \
  .pipe(LGBMClassification(y=y_train))

table.fit(x_train)
result = table.transform(x_test)
table.transform_single(x_test.to_dict("record")[0])  # 单条预测
```

## 示例脚本（scripts/，全部实测跑通）

可在安装 easymlops 后直接运行，产物（模型 pkl、样例 CSV 副本）写入 `scripts/output/`：

| 脚本 | 内容 | 备注 |
|------|------|------|
| `example_feature_engineering.py` | 特征工程(上)：清洗/派生/编码/特征选择 4 板块 | 无额外依赖 |
| `example_feature_engineering_advanced.py` | 特征工程(下)：降维/SQL/Pipeline操作/质量检查/性能优化/全流程串联 | 无额外依赖 |
| `example_classification.py` | 分类训练/评估/单条预测/save+load 一致性 | 生成 `output/cls_model.pkl` |
| `example_regression.py` | Parallel 并行 LGBM+线性回归，RMSE/R² 评估 | 无额外依赖 |
| `example_timeseries.py` | ARIMA 训练预测 + pickle 持久化 | 需 statsmodels |
| `deploy_fastapi.py` | FastAPI 加载模型提供 /predict、/health | 需先跑分类脚本；需 fastapi、uvicorn |

特征工程样例（两个脚本共 9 大板块，每块均有输出断言）：

1. 数据清洗与类型规范化：`FixInput`/`TransTo*`/`FillNa`(fill_mode+fill_detail)/`DropCols`/`TransToLower`
2. 特征派生：二元运算 `Add/Divide`(left/right_col_name)、多列汇总 `Sum/Mean`(drop_input=False)、日期特征 `DateMonthInfo/DateHourInfo`、交叉特征 `CrossCategoryWithNumber/CrossNumberWithNumber`、`Bins/Clip/Tanh/IsNull`
3. 特征编码：`OneHot/Label`(Parallel 并行)、`TargetEncoding`(y，含折外防泄漏 cv=5)、`WOEEncoding`(y，风控 ln(good%/bad%)，坏率高类别为负)、`LGBMLeafEncoder`（输出整体替换为叶子列）
4. 特征选择：`MissRate/Variance/PersonCorr/Chi2/IV` 过滤器 + `LREmbed/LGBMEmbed` 嵌入式
5. 特征降维：`PCADecomposition`
6. SQL 表达式派生列：`SQL(sql="(age*score)/2 as ...")`
7. Pipeline 操作与质量检查：切片 `p[0]`、`transform_single`、减法运算符（有缺陷，见陷阱）、`check_transform_function_pipeline`
8. 性能优化：`ReduceMemUsage`/`Dense2Sparse`
9. 全流程串联：清洗→派生→编码→选择，10 列扩展到 24 列

运行方式（在 skill 根目录）：

```bash
python scripts/example_classification.py
python scripts/deploy_fastapi.py   # 然后访问 http://127.0.0.1:8901/health 与 /predict
```

测试数据样例（`assets/data/`，由脚本确定性生成，可直接查看）：

- `fe_sample_raw.csv`：特征工程原始样例（数值/类别/日期列，含缺失值、零方差列、全缺失列）
- `fe_sample_full.csv`：全流程特征工程输出样例（10 列 -> 24 列）
- `sample_classification.csv`：二分类数据（8 数值特征 + 类别列 gender）
- `sample_regression.csv`：回归数据（6 数值特征 + 类别列 region）
- `sample_timeseries.csv`：200 点随机游走序列

## 离线安装

skill 已随附 wheel（`assets/easymlops-0.2.19-py3-none-any.whl`，与 PyPI 最新版本一致），可直接本地化安装：

```bash
pip install <本skill目录>/assets/easymlops-0.2.19-py3-none-any.whl
```

注意：wheel 不携带依赖，核心功能仍需安装 lightgbm、scikit-learn、pandas；0.2.4 起 psutil、matplotlib、arch（GARCH）已在依赖声明中；时序深度模型另需 torch，部署另需 fastapi、uvicorn。

## Spark 与 HDFS（v0.2.8+）

**transform_spark（pyspark 分布式变换）**：`TablePipeLine` 与任意单 pipe 均有该算子，结果与本地
`transform`/`transform_single` 一致（行级确定变换，mapInPandas 分区计算）：

```python
import pyspark
from pyspark.sql import SparkSession
spark = SparkSession.builder.master("local[*]").getOrCreate()
out = pipeline.transform_spark(spark_df)   # 返回 pyspark DataFrame
```

- 仅行级变换 pipe 支持（TS 窗口类 `distributed_safe=False` 会显式拒绝）
- 参数须可 pickle：`PredictionPostProcess(mapping=lambda...)` 等含 lambda 的 pipe 需改传模块级函数
- pyspark 懒导入：`pip install pyspark`（driver/executor 需 pandas 版本一致）
- Spark 不保证全局行序：`transform_spark` 输出行序与输入无对应关系，需要行对齐时自行带唯一键列
- 分类模型输出列名（整数类别标签）在 Spark 输出中会字符串化（"0"/"1"）
- Windows 本地运行需 JAVA_HOME（Spark 3.5 支持 8/11/17）；`PYSPARK_PYTHON` 建议设为当前解释器
- 验收：`tests/test_spark_hdfs.py`（12 项，含 Spark local 端到端一致性，max diff=0.0）

**HDFS 模型文件**：全部 save/load 走统一存储层（`easymlops/core/storage.py`），本地路径行为不变，
远程路径经 fsspec 透明读写：

```python
pipe.load("webhdfs://user@nn:9870/models/x.pkl")   # WebHDFS REST, 无需 JVM
pipe.save("webhdfs://user@nn:9870/models/x.pkl")
# webhdfs://path 省写: 设 WEBHDFS_HOST / WEBHDFS_PORT(默认9870) / WEBHDFS_USER 环境变量
# hdfs:// 走 pyarrow HadoopFileSystem(需 JVM/libhdfs)
```

## 额外依赖（按需安装）

```bash
# YOLO 视觉任务
pip install "numpy>=1.24.4,<2" "torch>=1.12.0" "torchvision>=0.13.0" ultralytics

# Spark 分布式变换(transform_spark)
pip install pyspark

# OCR 任务(RapidOCR, 推荐: 轻量 ONNX, CPU 20-50ms)
pip install rapidocr onnxruntime
# OCR 任务(PaddleOCR, 官方 SOTA: 需 paddlepaddle 框架; py3.8 用 paddleocr==2.10.x)
pip install paddleocr paddlepaddle
# OCR 任务(VLM 适配器: 需 OpenAI 兼容视觉模型服务, requests 已随依赖)
# OCR 任务(EasyOCR, 原型级: 较重且慢)
pip install easyocr
pip install "numpy<2" "Pillow<10" "torch>=1.12.0" "torchvision>=0.13.0"
```

注意：YOLO 场景要求 numpy 1.x（<2）；OCR 场景要求 Pillow<10。

## 参考文档（references/docs/）

以下文档已全部对照 easymlops 0.2.10 实测校正（含导入、构造参数、方法存在性），可直接按文档编写代码。torch 深度模型签名与持久化亦已实测通过（见文末版本实测陷阱第 7 条）。

按需加载对应文档，不要一次性全部读取：

| 任务场景 | 应读取的文档 |
|---------|-------------|
| 表格数据建模（预处理/编码/模型/评估） | [01_table.md](./references/docs/01_table.md) |
| NLP 任务 | [02_nlp.md](./references/docs/02_nlp.md) |
| 时序任务 | [03_timeseries.md](./references/docs/03_timeseries.md) |
| Pipeline 链式调用、切片、组合、回调检查 | [04_pipeline.md](./references/docs/04_pipeline.md) |
| 模型保存与加载 | [05_persistence.md](./references/docs/05_persistence.md) |
| Flask/FastAPI 生产部署 | [06_deploy.md](./references/docs/06_deploy.md) |
| 特征存储 | [07_storage.md](./references/docs/07_storage.md) |
| AutoML 与 LLM 集成 | [08_automl.md](./references/docs/08_automl.md) |
| 常用类速查表（所有 Pipe 类及参数） | [09_cheatsheet.md](./references/docs/09_cheatsheet.md) |
| 端到端完整示例 | [10_example.md](./references/docs/10_example.md) |
| YOLO 视觉任务 | [11_yolo.md](./references/docs/11_yolo.md) |
| OCR 文本识别 | [12_ocr.md](./references/docs/12_ocr.md) |
| LLM/决策模型（类 Jev 生态）与 LoRA 微调 | [13_llm.md](./references/docs/13_llm.md)；微调四段 demo：docs/llm_finetune_demo.py（choice+score 混合，实测跑通） |
| JEPA 家族（五模态自监督表征预训练） | [14_jepa.md](./references/docs/14_jepa.md)：TSJEPA/TSJEPAClassification/TabularJEPA/TextJEPA/I-V-JEPA 统一机制+API+塌缩教训 |

## Kaggle 优胜方案挖掘（kaggle_solutions/ 子技能，离线自包含）

内含 **721 场比赛元数据 + 1275 篇头部优胜方案全文**（离线语料随仓库分发），用于为当前建模任务匹配历史优胜打法并挖掘可落地为 pipe 的技术。

```bash
cd skills/kaggle_solutions
python scripts/kaggle_solutions.py search <关键词> --solutions   # 检索比赛/方案
python scripts/kaggle_solutions.py read <number> <rank>          # 读离线方案全文
python scripts/kaggle_solutions.py grep "pseudo-labeling"        # 语料全文检索
python scripts/match_task.py "当前任务描述" --out report.md        # 任务→相似比赛→优化清单
python scripts/embedding_index.py build                          # 重建 TF-IDF 语义索引(下载新语料后)
python scripts/_tech_scan.py                                     # 技术×词频统计(补 pipe 优先级依据)
```

注意：
- 语料增量下载需 playwright-cli + Edge/Chrome（`scripts/download_solutions.py`），下载后重建索引
- `data/index/`（0.7MB）为可再生缓存，已 gitignore；`data/pages/` 与元数据随仓库分发
- 挖掘结论与 pipe 落地节奏见 docs/RELEASE.md 同代的 `tests/test_new_pipes.py`（SeedAveraging/PseudoLabelPipe/PredictionPostProcess 即来源于此）

## 业务任务 Playbook（references/playbooks/，迭代优化指导）

面向具体业务场景的建模迭代闭环指导，每篇含：标签/样本 checklist、实测 API 的 Pipeline 模板、迭代路径、工具缺口（外补方案）。业务规则留作业务方填写。

| Playbook | 任务 |
|----------|------|
| [00_framework.md](./references/playbooks/00_framework.md) | 通用迭代优化框架（7 步闭环 + 工具缺口总表） |
| [01_underwriting.md](./references/playbooks/01_underwriting.md) | 核保风控（WOE/IV + 双模型 + 阈值分流） |
| [02_claims_risk.md](./references/playbooks/02_claims_risk.md) | 理赔风控（表格+NLP 双路 + 相似案件检索） |
| [03_renewal_churn.md](./references/playbooks/03_renewal_churn.md) | 易续保 + 客户流失预警（同族合并） |
| [04_recommendation_cross_sell.md](./references/playbooks/04_recommendation_cross_sell.md) | 推荐系统 + 交叉销售（FM/CTR + Faiss 召回） |
| [05_fraud_aml.md](./references/playbooks/05_fraud_aml.md) | 反欺诈/反洗钱（极不平衡，重采样外补） |
| [06_collection_limit.md](./references/playbooks/06_collection_limit.md) | 催收评分/额度管理（两段式，vintage 外补） |
| [07_marketing_response.md](./references/playbooks/07_marketing_response.md) | 营销响应（uplift 两模型法外补方案） |
| [08_pricing_amount.md](./references/playbooks/08_pricing_amount.md) | 车险定价/赔付金额/医疗费用（回归两段式，GLM 缺口） |
| [09_forecasting_ts.md](./references/playbooks/09_forecasting_ts.md) | 保费/赔付率/需求时序预测（含股价预测定位与限制说明） |
| [10_claims_nlp_ocr.md](./references/playbooks/10_claims_nlp_ocr.md) | 理赔文本分类 + 单证发票 OCR 审核 |

## MLE 方法论参考（references/mly/，源自 Andrew Ng《Machine Learning Yearning》）

在做建模任务的策略决策（数据集划分、评估指标设计、误差分析、瓶颈诊断、流水线架构取舍）时，按需加载对应文档；不要一次性全部读取：

| 决策场景 | 应读取的文档 |
|---------|-------------|
| 全书结构与核心思想速览、方法论→easymlops 映射 | [mly/00_overview.md](./references/mly/00_overview.md) |
| 开发/测试集划分、单一数字评估指标、优化/满足指标 | [mly/01_datasets_and_metrics.md](./references/mly/01_datasets_and_metrics.md) |
| 误差分析（错误样本分桶、Eyeball/Blackbox dev set、错标清理） | [mly/02_error_analysis.md](./references/mly/02_error_analysis.md) |
| 偏差/方差诊断、学习曲线、与人类水平对比 | [mly/03_bias_variance_learning_curves.md](./references/mly/03_bias_variance_learning_curves.md) |
| 训练/测试分布不一致、数据加权、人工数据合成、三分诊断 | [mly/04_data_mismatch.md](./references/mly/04_data_mismatch.md) |
| 优化验证测试、端到端 vs 分阶段流水线、分部件误差归因 | [mly/05_pipeline_architecture.md](./references/mly/05_pipeline_architecture.md) |

注：以上为原书方法论的自有语言提炼笔记（原书 CC BY-NC-SA，禁止商用），细节以原书（mlyearning.org 可免费获取）为准。与 playbooks/00_framework.md 的 7 步迭代闭环配套使用：①② 对应 01/04 文档，④⑤ 对应 02/03 文档，⑥⑦ 对应 05 文档。

## 诊断工具扩展（0.2.10 wheel 已包含以下全部能力）

为补齐 playbooks 反复外补的评估/诊断缺口，本仓库源码新增以下能力（`tests/test_diag_tools.py` 全部实测通过，含 auto_test 验收）：

| 能力 | 导入 | 说明 |
|------|------|------|
| PSI 分布漂移 | `from easymlops.table.utils import calc_psi` | 同分布 <0.1 稳定，>0.25 显著漂移 |
| KS 区分度 | `calc_ks(y_true, y_score)` | 返回 `{"ks", "ks_threshold"}` |
| Lift 表 | `calc_lift(y_true, y_score, bins=10)` | 按分数降序等频分箱，含 bad_rate/lift/cum_gain |
| 评分卡刻度 | `prob2score(prob, base_score=600, pdo=20, base_odds=1/19)` | 分数越高风险越低 |
| 重采样 | `resample(x, y, method="oversample"/"undersample"/"smote")` | 返回对齐的 (x,y)，**在构造 pipeline 前调用**（y 在构造时绑定）；smote 需 imblearn（懒加载） |
| 样本权重 | `LGBMClassification(y=y, weight=w)` / `LGBMRegression(y=y, weight=w)` | 长度需与 y 一致 |
| 概率校准 | `from easymlops.table.calibration import IsotonicCalibrationPipe` | 推荐用法：主 pipeline 先 fit，再 `calib.fit(table.transform(x_val)); table.pipe(calib)`（无偏）；简便用法 y=y_train 直接挂入（有偏） |
| 漂移监控 | `from easymlops.table.drift import DriftMonitorPipe` | 透传型 pipe，fit 记录基准分布，transform 逐列算 PSI：`pipe.last_psi_report_` / `pipe.last_drift_cols_`；可挂主链或 `set_branch_pipe`；也适用于模型分数监控（cols=[正类列名]） |

注意事项：
- pipe 的 `name` 默认是**类对象**而非字符串，按名检索 pipe 会失败；用 `[m for m in pipeline.models if isinstance(m, XxxPipe)]` 或整数索引。
- 仓库源码在 pandas<1.5 环境的兼容修复已合入（`copy_on_write` 设置改为防御式）。
- 校准/监控 pipe 的 y 必须与**实际流入该 pipe 的数据行**配对（`pipeline.fit(x)` 时校准 pipe 收到的是上游 transform 后的训练数据）。

## 关键注意事项

- 模型类 pipe（如 `LGBMClassification`）在 fit 时需要知道标签：构造时传入 `y=y_train`（`label=` 参数不被接受）。
- `Parallel` 内多个 pipe 的输出会自动按列拼接，模型 pipe 用 `prefix` 参数区分输出列名（如 `prefix="lgbm"`）。
- 使用 `easymlops.table.callback` 中的 `check_shape` / `check_columns` / `check_data_type` / `check_transform_function_pipeline` 验证 pipeline 正确性。
- 部署时用 `transform_single` 处理单条请求；保存的 pkl 在加载后无需重新 fit。

## v0.2.5 新增 pipe（Kaggle 优胜方案高频技术，实测见 tests/test_new_pipes.py）

| Pipe | 导入 | 说明 |
|------|------|------|
| SeedAveraging | `easymlops.table.ensemble` | 同构模型多种子训练并平均预测；`base_pipe` 须绑定 y，种子注入 `native_init_params`（LGBM 用 `seed`，sklearn 用 `random_state`）；LGBM 需配 bagging/feature_fraction 才能使种子生效 |
| PseudoLabelPipe | `easymlops.table.ensemble` | 伪标签半监督：`fit(train_df, unlabeled=test_df)`，分类按 `confidence` 筛高置信样本回填重训；transform 委托最终模型 |
| PredictionPostProcess | `easymlops.table.postprocess` | 预测后处理：`clip=(min,max)` / `threshold` 二值化 / `round_digits` / `mapping`，挂 Pipeline 尾部 |
| GroupAggregateFeatures | `easymlops.table.features` | 分组聚合特征：按 `group_cols` 对数值列 mean/std/min/max/median/count 回填到行，未见组回退全局值 |
| CountEncoding | `easymlops.table.encoding` | 频次编码：类别取值出现次数/占比（`normalize`） |
| CategoryCross | `easymlops.table.encoding` | 类别×类别交叉列（拼接新类别），接 TargetEncoding/CountEncoding 完成编码 |
| ClusterFeatures | `easymlops.table.features` | KMeans 簇编号+距离特征 |
| QuantileClip | `easymlops.table.features` | 分位数截断 Winsorize（自动上下界） |
| LogTransform / SqrtTransform | `easymlops.table.features` | log1p / 平方根变换（右偏分布） |
| CorrFilter | `easymlops.table.feature_selection` | 高相关列去重（`threshold`，可传 `y` 保留与目标更相关者） |
| NullImportanceFilter / RFEFilter | `easymlops.table.feature_selection` | 空重要性筛选（y 打乱对照）/ LGBM 重要性递归消除；须构造时传 `y` |
| TextTfidfSvd | `easymlops.table.text_features` | 文本列 → TF-IDF → TruncatedSVD 压缩特征，让 LGBM 消费自由文本 |
| OptunaTuner | `easymlops.table.tuner`（需 optuna） | 对模型 `native_init_params` 贝叶斯搜索，CV 评估后全量重训；`search_space` 为 dict[param→callable(trial)] |
| TargetEncoding 增强 | `easymlops.table.encoding` | 新增 `smoothing_k`（标准平滑）与 `cv`（`fit_transform_oof` 折外编码防目标泄漏） |
| TabularMLPClassification / TabularMLPRegression | `easymlops.table.nn`（需 torch） | 表格 MLP：数值自动标准化、类别自动 Embedding（未见值→id 0）；分类输出概率列、回归输出 pred 列；权重随 save/load 持久化 |
| StackingClassification | `easymlops.table.ensemble`（v0.2.7） | 分类 OOF 堆叠：StratifiedKFold 折外概率 → meta 模型；`base_pipes`/`meta_pipe` 均须绑定 y |
| DistillationPipe | `easymlops.table.distillation`（v0.2.7） | 知识蒸馏：教师(LGBM 等)软标签 + `alpha`/`temperature` 混合训练学生 TabularMLP；save/load 持久化学生 |
| TextStatsFeatures | `easymlops.table.text_features`（v0.2.7） | 文本统计特征：长度/词数/数字占比/大写占比 |
| AnomalyScoreFeatures | `easymlops.table.features`（v0.2.7） | IsolationForest 异常分数特征列 |
| ClusterFeatures(method="gmm") | `easymlops.table.features`（v0.2.7） | 聚类特征新增 GMM 后端（负加权对数概率作为距离代理） |
| TabularMLP loss 选项 | `easymlops.table.nn`（v0.2.7） | `loss="focal"`(+`focal_gamma`) / `class_weight={类别id: 权重}`；`_train` 支持软标签(2D 概率目标) |
| group_kfold_eval | `easymlops.table.validation`（v0.2.7） | GroupKFold 分组防泄漏 CV 评估：`build_model(fold_y)` 回调注入折标签，返回 scores/mean/std |
| TabNetClassification / TabNetRegression | `easymlops.table.nn`（v0.2.8，需 torch） | TabNet 风格：sparsemax 特征选择掩码 + 多步决策 + 输出聚合（`n_d/n_a/n_steps/gamma`），复用 TabularMLP 管线 |
| AugmentationPipe | `easymlops.table.ensemble`（v0.2.10） | 训练集增强后训练：`method="smote"/"oversample"/"mixup"/"gaussian"`；GBDT 对插值增强不敏感，主要使 NN/线性受益 |
| HillClimbingStackingClassification | `easymlops.table.ensemble`（v0.2.10） | 分类爬山堆叠：输入 Parallel(模型组) 概率列，逐类 StratifiedKFold+AUC 贪心加权，输出归一化概率 |
| FFTSpectralFeature | `easymlops.ts.features`（v0.2.10） | 滚动窗 FFT 频谱特征（power/domfreq/top-k 幅值），周期/振荡检测 |
| TabularMLP label_smoothing | `easymlops.table.nn`（v0.2.10） | `label_smoothing=0.1` 平滑标签（走软标签 CE） |
| DecisionModelPipe | `easymlops.llm`（v0.2.12，类 Jev 决策模型） | state + typed questions(choice/score/noul) → 校准概率列，单次前向；后端 laya(本地)/service(Jev 兼容 HTTP)；laya 真实推理需 py3.9+ |
| LoRAFineTuner | `easymlops.llm`（v0.2.12，需 transformers+peft） | LoRA/QLoRA 微调：`auto_adapt()` 自动推断 target_modules（兼容 GPT 系 Conv1D/Qwen/ModernBERT），`train_sft`/`train_decision`/`load_adapter`/`merge_and_export`；<1B 模型单卡 8GB 可跑 |
| DecisionSampleGenerator | `easymlops.llm`（v0.2.12） | 微调训练数据流水线：带标签表格 → Jev 契约样本；choice 的 criteria 从数据派生（显式给出则为封闭标签空间，未知标签行跳过）；`split` 可复现。完整链路：generate → split → tuner.train_decision |
| DecisionModelServer | `easymlops.llm`（v0.2.13，需 fastapi+uvicorn） | 服务化部署模板：`DecisionModelServer(pipe).run(port=8900)` 把决策管道暴露为 Jev 兼容 HTTP `/v1/systemone`（默认题目 + 动态题目透传），与 `backend="service"` 客户端对偶互调 |
| DecisionModelEvaluator / TemperatureCalibrator | `easymlops.llm`（v0.2.15） | 决策模型质量评估（choice 准确率/noul AUC/score MAE + ECE 校准误差 + 置信度分桶）与温度缩放校准（标准 logit 参数化，验证集拟合 T 降过度自信——Jev 生态核心指标） |
| TextEmbeddingPipe | `easymlops.table.text_features`（v0.2.16，需 transformers+torch） | 文本列 → 预训练句向量特征（AutoModel mean pooling，L2 归一化，模型懒加载）：all-MiniLM-L6-v2 英文 384 维（相似句余弦 0.71 vs 无关 0.05）/ bge-small-zh-v1.5 中文 512 维（0.78 vs 0.34），CPU 可跑 |
| AdversarialValidationPipe | `easymlops.table.ensemble`（v0.2.17，第四波挖掘） | 对抗验证：区分训练/测试分布（HistGradientBoosting），输出 `adv_prob` 特征 + `shift_auc_` 偏移诊断（>0.7 显著）；构造时绑定 y 与 test_df |
| MultiSeedAveragingPipe | `easymlops.table.ensemble`（v0.2.17，第四波挖掘） | 多种子平均：同配置多种子副本训练，预测/概率平均（方差缩减）；base_pipe 绑定 y，seeds 列表 |
| PolynomialInteractionPipe | `easymlops.table.features`（v0.2.17，第四波挖掘） | 数值列两两乘积交互特征 `{a}_x_{b}`（树模型对乘法交互不敏感，显式化常带增益） |
| ThresholdOptimization | `easymlops.table.postprocess`（v0.2.17，第四波挖掘） | 二分类阈值优化：验证集网格搜索 F1 最优阈值二值化（默认 0.5 常非最优，实测 0.787→0.986） |
| audit_leakage | `easymlops.table.validation`（v0.2.18，第五波挖掘） | 数据泄漏审计：目标泄漏/分布漂移(std 归一)/时间乱序/重复行四类检查；第五波语料最高热度（80 次/34 篇） |
| WaveletFeaturePipe | `easymlops.ts.features`（v0.2.18，第五波挖掘，需 PyWavelets） | 滚动窗小波分解能量占比（approx + detail_1..L，和为 1），对突变/非平稳比 FFT 更敏感；批量/单条口径一致 |
| TabularMLP early stopping | `easymlops.table.nn`（v0.2.19，第五波挖掘） | `early_stop_patience` 启用（划 eval_fraction 验证集，patience 轮无改善停止并恢复最佳权重），默认关闭；LGBM sample_weight 经 native_fit_params 透传 |
| DriftMonitor | `easymlops.core.monitor`（v0.2.21） | 线上漂移监控闭环：参考数据 + 线上数据 → 对抗验证 shift_auc + 列级 std 漂移 + 质量门禁 → tracker 记录 + 告警回调；`watch()` 一次调用完成检查/记录/告警 |
| ModelRegistry | `easymlops.core.registry`（v0.2.21） | 模型注册表：版本自增注册（完整 pickle）、production 指针 + 指标门禁（gate 回调拒绝不达标版本）、rollback 一键回滚、production 保护删除；与 DriftMonitor/audit_leakage 组成发布闭环。CI：.github/workflows/ci.yml（py3.8，12 套件轻量子集） | meta.json 记录 easymlops_version + load 版本比对告警（0.2.39）。
| XGB/CatBoost 四件套 | `easymlops.table.classification/regression`（v0.2.21） | XGBoost/CatBoost 分类回归（sklearn API，objective/loss 自动按任务覆盖）：与 LGBM 并列成三引擎，StackingClassification 可多引擎组合（实测三引擎 stacking AUC 0.999）；需 xgboost>=1.7/catboost>=1.2（老版本与新 pandas 不兼容） |
| ConformalPrediction | `easymlops.table.postprocess`（v0.2.21） | 保形预测区间（split conformal）：校准集拟合残差分位数，transform 输出 pred_lower/pred_upper，分布无关覆盖率（实测 2000 样本 alpha=0.1 覆盖 0.896）；与 ThresholdOptimization/TemperatureCalibrator 同属可信输出层。LocalStorage 已有测试覆盖（tests/test_conformal_storage.py 含注入防护固化） |
| TabularMLP.export_onnx | `easymlops.table.nn.NNBase`（v0.2.21） | torch 模型 → ONNX（双输入 num_x/cat_x，动态 batch，opset 13）：onnxruntime 与 torch 完全一致（实测 6e-08）；无 cat 列模型图仅 num_x；需 torch>=2.4（numpy 2 兼容）+ onnxruntime>=1.19；py3.10 环境全量验证 |
| DecisionModelPipe laya 真实后端 | `easymlops.llm.decision`（v0.2.21 修复，0.2.28 补 score，0.2.29 补 noul） | laya 本地 ModernBERT 真实推理（convaiinnovations/laya 421M，py3.10 + transformers>=4.48）；_call_laya 归一化三题型：choice 题 probabilities 嵌套→展平顶层；score 题 laya 返回 {score, legend, probabilities(keys 为 index)} 无 level 键→补 level=legend[argmax] 并把概率 keys 映射回等级名；**noul 题 laya 返回 {noul: p}→补 p 键**（否则 _expand 输出全 None）；混合题型一次前向并行回答；实测 choice 0.98/0.02 双向 + score lvl0=0.83 归一 + noul 愤怒 0.878 vs 友好 0.056；测试 test_laya_real.py 10 项（模型缓存后离线可跑） |
| export_decision_onnx | `easymlops.llm.export`（v0.2.21） | 决策模型本体 → ONNX（laya agent.model，5 输入 input_ids/attention_mask/marker_pos/marker_mask/qtype → logits/act，opset 14）：实测 logits 6.7e-06 / act 1.2e-03 一致；序列构建借 laya 的 build_sequence/collate_items，后处理同源；需 torch>=2.4 + onnxruntime>=1.19（opset 14 因 scaled_dot_product_attention）；测试 test_decision_onnx.py |
| TSJEPA | `easymlops.ts.jepa`（v0.2.31，v0.2.36 半监督 API） | 时序 JEPA 自监督预训练 + 下游 forecast（LeCun 路线）：Phase 1 表征空间遮蔽预测（context 75% patches → predictor 预测尾部 25% patches 表征，MSE 于 latent space）+ EMA target encoder（动量 0.99）；Phase 2 EMA 权重初始化下游 + 线性 forecast 头；下游接口兼容 TorchForecastMixin（持久化/单条流式）；实测周期序列 forecast MAE 0.348、预训练 loss 1.05→0.95；save/load 需先恢复维度属性再载权重；测试 test_ts_jepa.py 7 项；纯 torch 零新依赖 |
| TSJEPAClassification | `easymlops.ts.jepa`（v0.2.34，v0.2.36 半监督 API） |
| ChronosForecast | `easymlops.ts.chronos`（v0.2.38） |
| AdaptiveConformalForecast | `easymlops.ts.aci`（v0.2.40） |
| audit_labels | `easymlops.table.validation`（v0.2.41） |
| PipeExplainer | `easymlops.table.explain`（v0.2.42） | 三引擎 SHAP 可解释性（**零新依赖**，引擎原生 TreeSHAP）：shap_values（DataFrame 特征 SHAP+expected_value；LGBM 二分类取正类半段）+ top_features 单样本排序；仅数值特征（类别列先过 pipeline 编码）；**shap 包勿装**（要求 numpy<2.1 会破坏环境）；test_explain.py 12 | 标签错误检测（cleanlab 思路）：K 折 OOF 概率×类内自置信，注入 12% 错标召回 0.944；pipe 参数为**工厂回调 callable(y_fold)**（框架 pipe 构造时固化 num_class，deepcopy 后改 y 不回填）；suggested_labels margin=0.3 弱参考；test_audit_labels.py 5 | 时序自适应保形区间（ACI）：分布漂移下在线更新失败率（err 反馈 → alpha 降 → q 变宽，window 滚动残差）；包装任意 forecast pipe（calibrate 滚窗校准 + update 在线反馈 + coverage_report）；漂移 1.8× 实测 q 1.86→15.02 自适应；save/load 含在线状态；test_aci.py 7 | 时序基础模型 zero-shot forecast（Amazon Chronos T5，免训练冷启动；与 TSJEPA 训练式互补）；20 路采样均值+_forecast 前置 torch.manual_seed 保 save/load 确定性；依赖 chronos-forecasting==1.5.2（勿装 2.x 要求 torch>=2.7）；amazon/chronos-t5-small 首次自动下载；实测正弦 MAE 0.72（TSJEPA 训练后 0.35）；fit 需显式设框架字段；test_chronos.py 5 项 |
| ChronosForecast | `easymlops.ts.chronos`（v0.2.38） | 时序基础模型 zero-shot forecast（Amazon Chronos T5，免训练冷启动；与 TSJEPA 训练式互补）；20 路采样均值+_forecast 前置 torch.manual_seed 保 save/load 确定性；依赖 chronos-forecasting==1.5.2（勿装 2.x 要求 torch>=2.7）；amazon/chronos-t5-small 首次自动下载；实测正弦 MAE 0.72（TSJEPA 训练后 0.35）；fit 需显式设框架字段；test_chronos.py 5 项 | 时序 JEPA 分类（状态/异常检测）：自监督表征 + 冻结 encoder 线性分类头（CE）；y 与序列行对齐、每窗取窗末标签；transform 输出 {label, confidence}（末窗预测）；**分类头需 epochs=200/lr=1e-2 级别**（head-only 训练 lr 1e-3/30 epochs 欠拟合）；实测异常段幅值 1.6× 双向语义正确（abnormal 0.653/normal 0.962）；测试 test_ts_jepa_cls.py 6 项；**fit 需显式设 input_col_names/output_col_names（非 forecast 版无 _after_fit_）** |
| TextJEPAClassification | `easymlops.llm.text_jepa`（v0.2.35） | 文本 JEPA（句级表征预测，非 token 级 MLM）：token 遮蔽 15%（[MASK]，跳过特殊 token）→ encoder mean-pool → predictor 预测 EMA target 完整句表征；基于 prajjwal1/bert-tiny（4.4M CPU 可训，需 transformers）；`pretrain(corpus)` 无标注预训练 → `fit(df, text_col, y)` 分类微调；实测语义双向正确（refund 0.843/logistics 0.527）；测试 test_text_jepa.py 3 项 |
| IJEPAClassification / VJEPAClassification | `easymlops.vision.jepa`（v0.2.35） | 图像/视频 JEPA（轻量 CNN 版，零新依赖）：I-JEPA 图像 patch 网格遮蔽 30%（置 0）；V-JEPA 帧序列随机帧遮蔽 + 帧级 CNN + 时序 mean-pool；**预训练含 VicReg 方差正则（collapse_weight=5.0）**——遮蔽落在大片背景/常数区域时 predictor 退化为恒等映射致表征塌缩（feats std<0.05），正则后 feats std 0.6+；合成数据（条纹方向/移动亮块）train/test acc 1.0；**label 输出是原始标签值**（诊断勿用字符串 map 比较 int 标签）；测试 test_vision_jepa.py 8 项 |
| TabularJEPA | `easymlops.table.jepa`（v0.2.32，v0.2.33 半监督 API） |
| TabPFNClassification / TabPFNRegression | `easymlops.table.tabpfn`（v0.2.37） | 表格基础模型（先验式 transformer 零训练推理）：小表格（≤10k 行/≤100 特征）直接 SOTA；label 编码必须 sorted（TabPFN classes_ 为排序序，value_counts 顺序会镜像概率列——与 NNBase 不同）；零训练无独立权重——save/load 存训练数据重放 fit；依赖 tabpfn==2.0.9（python>=3.9，与 torch 2.4.1 兼容；10.5.0 要求 torch>=2.5 勿装）；回归 ckpt 需手动 hf_hub_download('Prior-Labs/TabPFN-v2-reg')；实测 auc 0.967（MLP 0.874）/r2 0.994；test_tabpfn.py 6 项 |
| TabPFNClassification / TabPFNRegression | `easymlops.table.tabpfn`（v0.2.37） | 表格基础模型（先验式 transformer 零训练推理）：小表格（≤10k 行/≤100 特征）直接 SOTA；label 编码必须 sorted（TabPFN classes_ 为排序序，value_counts 顺序会镜像概率列——与 NNBase 不同）；零训练无独立权重——save/load 存训练数据重放 fit；依赖 tabpfn==2.0.9（python>=3.9，与 torch 2.4.1 兼容；10.5.0 要求 torch>=2.5 勿装）；回归 ckpt 需手动 hf_hub_download('Prior-Labs/TabPFN-v2-reg')；实测 auc 0.967（MLP 0.874）/r2 0.994；test_tabpfn.py 6 项 | 表格 JEPA 自监督预训练 + 监督微调：随机遮蔽 ~30% 列（数值置 0/类别置未知 token）→ 表征空间遮蔽预测 + EMA target → embeddings+trunk 权重迁移（**默认冻结 trunk 只训 final 层——线性探测范式**）→ NNBase._train（已扩展 pretrained_model 参数注入）；**半监督两步 API（v0.2.33）**：`pretrain(unlabeled_df)` 无标注预训练（无需 y）→ `fit(labeled_df)` 自动迁移权重跳过内部预训练；**必须直接继承下游类，勿引入中间 mixin**（框架 get_params 按 __base__ 链遍历，mixin 使遍历提前终止致存档缺框架字段、load 后崩）；实测分类 auc 0.921-0.925、半监督 0.885；**分类概率列语义陷阱：列名是 id2label 的 key（int），id2label 由 value_counts 顺序决定，正类列必须经 pipe.id2label 反查**；测试 test_jepa.py 10 项（py3.8 无 onnx 自动 SKIP） |
| LoRAFineTuner laya 真实微调 | `easymlops.llm.finetune`（v0.2.21） | modernbert 决策模型真实 LoRA 训练：`train_decision` 分派（model_type 含 'laya'）→ marker 选项段 CE（目标 index 按 criteria keys 顺序，render_options 产出 "key: desc" 勿直接 index）→ peft 注入 encoder Linear；实测 4 样本 2 epochs loss 0.166→0.018、可训练参数 0.85%、adapter 装回 agent.system_one 推理正常；`load_laya_adapter(adapter_dir)` 装回；Agent 必须用 HF repo id（本地缓存根目录会读到顶层 config model_type='laya' 失败）；测试 test_laya_finetune.py（4/4，模型缓存后离线可跑） |
| py3.10 双环境 | 2026-12 起 | 主 py3.8 + py3.10（vnpy_env_py310）全量验证；py3.10 版本红线：torch==2.4.1（2.14.1 DLL 坏/<2.4 与 numpy2 不兼容）、onnxruntime==1.19.2、dask>=2024.8（旧版 np.round_ 崩）、scipy>=1.15/statsmodels>=0.15/PyWavelets>=1.6（ABI）；spark_hdfs+ts_all 双门禁已过；TSBoxCox 修复 scipy>=1.15 bracket 失败降级 lam=0.5（v0.2.25） |
| 单 pipe save/load | 任意 table pipe | `pipe.save(path)` / `pipe.load(path)`（参数快照，模型类 pipe 含底层模型对象；0.2.5 起基类支持） |

## 版本实测陷阱（对照 easymlops 0.2.6 验证，docs 部分描述有漂移）

以下差异已在真实环境验证，编写代码时以本节为准：

1. **`FillNa` 参数是 `fill_mode` 而非文档写的 `strategy`**，且 `fill_mode="mean"/"median"` 必须配合 `cols=[数值列列表]` 使用；`cols="all"` 遇到字符串列会因对字符串求均值而崩溃。指定值填充用 `fill_detail={"col": value}`。
2. **`MissRateFilter`/`VarianceFilter` 的参数是 `max_threshold`/`min_threshold`**，不是 `threshold`/`k`。语义：保留缺失率/方差落在 [min, max] 区间的列。两者对字符串列执行统计会报错，必须用 `cols=` 限定数值列。级联多个过滤器时，后一个过滤器的 `cols` 不能引用被前一个过滤掉的列。
3. **`FixInput` 默认 `reduce_mem_usage=True` 会把 float64 降为 float16**，可能导致数值方差溢出为 `inf`，进而被 VarianceFilter 误删；建模前建议 `FixInput(reduce_mem_usage=False)`。
4. **模型类不接受 `n_estimators`/`learning_rate`/`label=` 等构造参数**（会被 `**kwargs` 透传到 `object.__init__` 而报 TypeError）；且默认 `use_faster_predictor=True` 与 lightgbm 4.x 不兼容（要求模型版本 v3），需显式传 `use_faster_predictor=False`。输出列为各类别概率，列名是类别 id（如 "0"/"1"）。
5. **`TablePipeLine.load` 是实例方法**：`p = TablePipeLine(); p.load("model.pkl")`，不能 `TablePipeLine.load(...)`；`save()` 存的是参数字典而非整个对象。
6. **`ArimaRegression` 实际签名为 `(output_col, input_cols, p, d, q, seasonal_p/d/q, seasonal_period, exog_cols, group_cols, time_col)`**，文档中的 `time_period`/`forecast_horizon` 不存在；`transform` 会 forecast `len(s)` 步并追加 `output_col` 列（默认 `arima_predict`）。提供 `group_cols` 时每个组独立拟合一个模型（面板数据），`transform_single` 为该组 forecast 1 步。
7. **TS 预测模型的 `save/load` 会持久化拟合结果**：统计模型（ArimaRegression 家族/GarchRegression）持久化模型对象，torch 深度模型（NBeats/NHiTS/DeepAR/GP/TFT 家族/DeepState/Mamba/LiquidS4/VAE/NF/Diffusion）经 `TorchForecastMixin` 持久化 state_dict，load 后无需重新 fit 即可 transform。批量 transform 是多步 forecast（深度模型取输入序列末窗、统计模型从训练末端 forecast），与逐条 `transform_single`（以 fit 序列为历史起点推进窗口、输出首步预测）语义不同，预测类 pipe 不纳入 auto_test。VAE/Diffusion 的 transform 含随机采样，复现需固定 torch 种子。**深度模型不支持 `group_cols`**：面板数据用 `easymlops.ts.core.group_forecast.GroupForecast(model=模板模型, group_cols=..., time_col=...)` 包装（每组 deepcopy 一份模板独立拟合），同样支持 save/load 与单条推理。
8. **字符串列必须在模型 pipe 之前完成编码**（如 `OneHotEncoding`/`LabelEncoding`），否则 lightgbm 报 "pandas dtypes must be int, float or bool"。`OneHotEncoding(drop_col=True)` 为默认但原列可能保留，依赖 `LabelEncoding` 原地覆盖来消除原字符串列。
9. **`TablePipeLine` 无 `get_pipe_names()`/`pipes` 属性**，`transform` 的 `stop_at`/`start_from` 参数按 pipe 名匹配可能静默失效，调试时不要依赖它做分段排查。
10. **依赖**：0.2.4 起 `psutil`、`matplotlib`、`arch`（GARCH）已在依赖声明中；部署仍需自行安装 `fastapi`、`uvicorn`；TS 深度模型需 `torch`（可选依赖）。
11. **`Sum`/`Mean`/`Median` 默认 `drop_input=True`**，transform 后只输出汇总列、输入列被消费；需保留输入列时显式传 `drop_input=False`。二元运算（`Add` 等）则保留输入列。
12. **`LGBMLeafEncoder` 会把输出整体替换为叶子列**（`leaf_0..N`），不要与其它特征混在同一条管道尾部。
13. **运算符**：`-` 减法可用但会破坏原 pipeline 内部状态（input_col_names 被清空）且减法产物 transform 有缺陷；`+` 组合不支持（TypeError）。
14. **`Bins` 不限定 `cols` 时会对全部列（含字符串）执行分箱**而报错，需 `Bins(cols=[数值列], n_bins=...)`。
15. **`transform_single`** 的 record 字段需与 fit 输入列一致；复杂管道（含交叉特征等）可能触发 `input_col_names=None` 缺陷，单条推理建议用单行 DataFrame + `transform`。
16. **实测不稳定的 API（避免使用）**：`PSIFilter`（IndexError）、`DateDayDiff`（pandas 2 下报错）、`MapValues`（map_detail 对未覆盖值 KeyError）、`get_pipe/get_pipe_names/pipes`（不存在）。
