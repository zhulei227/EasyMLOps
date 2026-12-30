# Changelog

EasyMLOps 版本历史（PyPI: https://pypi.org/project/easymlops/）。
要点版——完整细节见各版本 git tag 与 commit。

## v0.2.42（当前）

- **PipeExplainer**（`easymlops.table.explain`）：三引擎 SHAP 可解释性
  接口——**零新依赖**（引擎原生 TreeSHAP：LightGBM pred_contrib /
  XGBoost pred_contribs / CatBoost ShapValues）；shap_values 输出
  DataFrame（特征 SHAP + expected_value；LGBM 二分类取正类半段），
  top_features 单样本贡献排序；实测三引擎 top1 特征一致；仅支持数值
  特征（类别列先过 pipeline 编码）；test_explain.py 12 项（py3.10）

## v0.2.41

- **audit_labels**（`easymlops.table.validation`）：标签错误检测
  （cleanlab 思路）——K 折 OOF 概率 × 类内自置信（StratifiedKFold +
  pipe 工厂回调），注入 12% 错标实测召回 0.944；suggested_labels 为
  margin 过滤弱参考（人工复核用）；test_audit_labels.py 5 项

## v0.2.40

- **AdaptiveConformalForecast**（`easymlops.ts.aci`）：时序自适应保形
  区间（ACI, Gibbs & Candès 2021）——分布漂移下静态 conformal 分位数
  失效，ACI 在线更新失败率（err 反馈 → alpha 降 → q 变宽）；包装任意
  forecast pipe（TSJEPA/ChronosForecast），calibrate 滚窗残差校准 +
  update 在线反馈 + coverage_report；实测漂移段幅值 1.8×：q 1.86→15.02
  自适应追漂移；save/load 含在线状态；test_aci.py 7 项（py3.10）

## v0.2.39

- **Registry 版本追踪**：register 的 meta.json 显式记录
  `easymlops_version`（pickle 恢复隐式绑定创建时类定义，显式化版本
  依赖）；load 时比对当前版本不一致打印 warning（不硬拒）；生产建议
  pin 库版本 + 升级后重新 register；test_registry.py 补 2 项断言

## v0.2.38

- **ChronosForecast**（`easymlops.ts.chronos`）：时序基础模型
  zero-shot forecast（Amazon Chronos T5，免训练冷启动，与
  TSJEPA 训练式互补）；20 路采样均值 + seed 确定性；依赖
  chronos-forecasting==1.5.2（勿装 2.x——要求 torch>=2.7）；
  实测正弦 MAE 0.72；test_chronos.py 5 项

## v0.2.37

- **TabPFN**（`easymlops.table.tabpfn`）：表格基础模型零训练推理
  （TabPFNClassification/Regression）；小表格（≤10k 行）SOTA——
  实测 auc 0.967（同数据 MLP 0.874）/reg r2 0.994；依赖
  tabpfn==2.0.9（python>=3.9，torch>=2.1 兼容框架 pin；**勿装
  10.5.0**——要求 torch>=2.5 会破坏环境）；回归 ckpt 需手动下载
  Prior-Labs/TabPFN-v2-reg；test_tabpfn.py 6 项

- **TSJEPA / TSJEPAClassification 半监督两步 API**：`pretrain(无标注
  时序)` → `fit()` 自动迁移 EMA 权重——ts 线与 table/text 线 API 对齐；
  test_ts_jepa.py 10 项 + test_ts_jepa_cls.py 9 项

## v0.2.35

- **JEPA 家族扩展**：TextJEPA（`easymlops.llm.text_jepa`，token 遮蔽句级
  表征预测，bert-tiny CPU 可训）、I-JEPA / V-JEPA（`easymlops.vision.jepa`
  新模块，图像 patch / 视频帧遮蔽，**VicReg 方差正则 collapse_weight=5.0
  防表征塌缩**）；合成数据 train/test acc 1.0；test_text_jepa.py 3 +
  test_vision_jepa.py 8

## v0.2.34

- **TSJEPAClassification**（`easymlops.ts.jepa`）：时序 JEPA 分类
  （状态/异常检测），自监督表征 + 冻结 encoder 线性头；实测异常双向
  语义正确；test_ts_jepa_cls.py 6

## v0.2.33

- **TabularJEPA 半监督两步 API**：`pretrain(无标注 df)` →
  `fit(labeled_df)` 自动迁移权重；test_jepa.py 扩至 10 项

## v0.2.32

- **TabularJEPA**（`easymlops.table.jepa`）：表格 JEPA 自监督预训练 +
  微调（列遮蔽表征预测 + 线性探测冻结 trunk）；NNBase._train 支持
  pretrained_model 注入与冻结参数过滤；分类 auc 0.925

## v0.2.31

- **TSJEPA**（`easymlops/ts/jepa.py`）：时序 JEPA 自监督预训练 +
  forecast（表征空间遮蔽预测 + EMA target encoder）；兼容
  TorchForecastMixin；forecast MAE 0.348

## v0.2.30

- **DecisionModelPipe noul 题归一化**：laya `{noul: p}` 无 p 键 → 补 p；
  三题型（choice/score/noul）端到端闭环；test_laya_real.py 10 项

## v0.2.29

- **DecisionModelPipe score 题归一化**：laya `{score, legend,
  probabilities(idx keys)}` 无 level 键 → 补 level=legend[argmax] 并映射
  概率键回等级名

## v0.2.28

- `_train_laya_decision` 支持 score 题（criteria list 分支）；
  新增 `docs/llm_finetune_demo.py`（四段微调 demo，实测 loss
  1.32→0.31）

## v0.2.27

- **LoRAFineTuner modernbert 决策模型真实 LoRA 训练**：train_decision
  分派 model_type='laya' → marker 选项段 CE；load_laya_adapter 装回
  推理；实测 loss 0.166→0.018、可训练 0.85%；test_laya_finetune.py 4

## v0.2.26

- TSBoxCox scipy>=1.15 兼容；**py3.10 双门禁**（py3.8 + py3.10 双环境
  CI/本地验证矩阵）

## v0.2.25

- **export_decision_onnx**：决策模型本体 → ONNX（laya agent.model 5 输入，
  opset 14），logits/act 一致性实测 6.7e-06

## v0.2.24

- export_onnx（TabularMLP 双输入动态 batch，onnx-vs-torch 6e-08）；
  laya 真实后端修复

## v0.2.23

- ConformalPrediction 保形预测区间（分布无关覆盖率）；LocalStorage 测试

## v0.2.22

- XGBoost/CatBoost 四件套（sklearn API）+ 三引擎 StackingClassification

## v0.2.21

- 安全修复（eval 输入校验）；**DriftMonitor**（在线漂移监控）；
  **ModelRegistry**（版本注册/指标门禁/回滚）；CI（GitHub Actions）；
  LoRAFineTuner（通用 LoRA 微调接口）；laya 真实后端接入
  （DecisionModelPipe backend='laya'）

## v0.2.19-0.2.20

- audit_leakage 泄漏审计（四类检查）；WaveletFeaturePipe（时序小波
  能量特征）；TabularMLP early stopping

## v0.2.4-0.2.18

- 框架成型期：table/ts/nlp/ocr/automl 五线管线、TablePipeLine 组合、
  spark/hdfs 大数据支持、distillation/stacking/adversarial validation/
  multi-seed averaging 等进阶组件（详见各版本 git tag）

## 环境备忘（py3.10 vnpy_env_py310）

- torch 2.4.1+cpu 与 torchvision **必须严格配对 0.19.1+cpu**（0.20.1 对应
  torch 2.5，混装 → `torchvision::nms does not exist`）；torchvision
  0.29.x 为纯 Python 新架构，需 torch 2.10+，勿与 2.4.x 混装
- **勿在 py3.10 安装 ultralytics/easyocr**：其依赖解析会把 torch 升到
  2.14.1（DLL 崩）并破坏 numpy/ml_dtypes/onnx 链；yolo/ocr 线在主 py3.8
  环境验证
- 正确组合：torch 2.4.1+cpu / torchvision 0.19.1+cpu / numpy 2.2.6 /
  onnx 1.23.2 / onnxruntime 1.19.2
- **requirements 上界策略**：无上界的包在 CI 会解析到最新版致
  漂移红灯（同代码上次绿下次红）——按本地实测绿组合收紧：
  numpy>=1.24.4,<2.3 / pandas<2.1 / scipy<1.11 / sklearn<1.1 /
  statsmodels<0.15 / arch<5.7 / dask<2024.8；新依赖（tabpfn==2.0.9 /
  chronos-forecasting==1.5.2）装前必 --dry-run 查 Would install

## 环境备忘（py3.10 vnpy_env_py310）

- torch 2.4.1+cpu 与 torchvision **必须严格配对 0.19.1+cpu**（0.20.1 对应
  torch 2.5，混装 → `torchvision::nms does not exist`）；torchvision
  0.29.x 为纯 Python 新架构，需 torch 2.10+，勿与 2.4.x 混装
- **勿在 py3.10 安装 ultralytics/easyocr**：其依赖解析会把 torch 升到
  2.14.1（DLL 崩）并破坏 numpy/ml_dtypes/onnx 链；yolo/ocr 线在主 py3.8
  环境验证
- 正确组合：torch 2.4.1+cpu / torchvision 0.19.1+cpu / numpy 2.2.6 /
  onnx 1.23.2 / onnxruntime 1.19.2
