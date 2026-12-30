# 常用类速查表

## 预处理 (preprocessing) - 一元操作

| 类名 | 说明 | 关键参数 |
|------|------|---------|
| FixInput | 固定输入列顺序和数据类型 | cols |
| DoNoThing | 空操作 | - |
| FillNa | 空值填充 | cols, fill_mode, fill_detail |
| TransToCategory | 转换为类别 | cols |
| TransToFloat | 转换为浮点 | cols |
| TransToInt | 转换为整数 | cols |
| TransToLower | 转小写 | cols |
| TransToUpper | 转大写 | cols |
| SelectCols | 选择列 | cols |
| DropCols | 删除列 | cols |
| ReName | 重命名 | cols |
| Replace | 替换值 | cols, source_values, target_value |
| ClipString | 字符串裁剪 | cols, clip_detail |
| Clip | 数值裁剪 | clip_detail, percent_range |
| IsNull | 空值判断 | cols |
| IsNotNull | 非空判断 | cols |
| Abs | 绝对值 | cols |
| MapValues | 值映射 | cols, map_detail |
| MinMaxScaler | 归一化 | decimals（作用于全部数值列） |
| Normalizer | 标准化 | decimals（作用于全部数值列） |
| Bins | 分箱 | n_bins, strategy |
| Tanh | Tanh激活 | cols |
| Relu | ReLU激活 | cols |
| Sigmoid | Sigmoid激活 | cols |
| Swish | Swish激活 | cols |
| DateMonthInfo | 月份信息 | cols |
| DateHourInfo | 小时信息 | cols |
| DateMinuteInfo | 分钟信息 | cols |
| DateTotalMinuteInfo | 总分钟数 | cols |

## 预处理 (preprocessing) - 二元操作

| 类名 | 说明 | 关键参数 |
|------|------|---------|
| Add | 加法 | left_col_name, right_col_name, output_col_name |
| Subtract | 减法 | left_col_name, right_col_name, output_col_name |
| Multiply | 乘法 | left_col_name, right_col_name, output_col_name |
| Divide | 除法 | left_col_name, right_col_name, output_col_name |
| DivideExact | 精确除法 | left_col_name, right_col_name, output_col_name |
| Mod | 取模 | left_col_name, right_col_name, output_col_name |
| Equal | 等于 | left_col_name, right_col_name, output_col_name |
| GreaterThan | 大于 | left_col_name, right_col_name, output_col_name |
| GreaterEqualThan | 大于等于 | left_col_name, right_col_name, output_col_name |
| LessThan | 小于 | left_col_name, right_col_name, output_col_name |
| LessEqualThan | 小于等于 | left_col_name, right_col_name, output_col_name |
| And | 与运算 | left_col_name, right_col_name, output_col_name |
| Or | 或运算 | left_col_name, right_col_name, output_col_name |
| DateDayDiff | 日期天数差 | left_col_name, right_col_name, output_col_name |

## 预处理 (preprocessing) - 多列操作

| 类名 | 说明 | 关键参数 |
|------|------|---------|
| Sum | 求和 | cols, output_col_name |
| Mean | 平均值 | cols, output_col_name |
| Median | 中位数 | cols, output_col_name |
| CrossCategoryWithNumber | 类别×数值 | left_col_name, right_col_name, operate_name |
| CrossNumberWithNumber | 数值×数值 | left_col_name, right_col_name, operate_name |
| ExtractLastName | 提取姓氏 | name_col, new_col, split_char |

## 编码 (encoding)

| 类名 | 说明 | 关键参数 |
|------|------|---------|
| LabelEncoding | 标签编码 | cols |
| OneHotEncoding | 独热编码 | cols |
| TargetEncoding | 目标编码 | cols, y |
| WOEEncoding | WOE编码（风控经典，语料热度 19/6）：`WOE = ln(good% / bad%)`（坏率高类别为负），woe_map_detail/show_detail 查明细；测试已补齐（second_pipes） | cols, y(绑定), drop_col, error_value |

## 降维 (decomposition)

| 类名 | 说明 | 关键参数 |
|------|------|---------|
| PCADecomposition | PCA降维 | n_components |
| NMFDecomposition | NMF分解 | n_components |
| LDADecomposition | LDA主题 | n_components |
| KernelPCADecomposition | Kernel PCA | n_components |
| FastICADecomposition | FastICA | n_components |
| DictionaryLearningDecomposition | 字典学习 | n_components |
| MiniBatchDictionaryLearningDecomposition | 迷你批字典学习 | n_components |
| TSNEDecomposition | t-SNE | n_components |
| MDSDecomposition | MDS | n_components |
| IsomapDecomposition | Isomap | n_components |
| SpectralEmbeddingDecomposition | 谱嵌入 | n_components |
| LocallyLinearEmbeddingDecomposition | LLE | n_components |
| TCADecomposition | TCA迁移学习 | n_components, kernel_type |

## 特征选择 (feature_selection) - 过滤式

| 类名 | 说明 | 关键参数 |
|------|------|---------|
| MissRateFilter | 缺失率过滤 | max_threshold |
| VarianceFilter | 方差过滤 | min_threshold |
| PersonCorrFilter | Pearson相关 | y, min/max_threshold |
| Chi2Filter | 卡方检验 | y, min/max_threshold |
| PValueFilter | P值过滤 | y, min/max_threshold |
| MutualInfoFilter | 互信息 | y, min/max_threshold |
| IVFilter | IV值过滤 | y, min/max_threshold |
| PSIFilter | PSI稳定性 | oot_x, min/max_threshold |

## 特征选择 (feature_selection) - 嵌入式

| 类名 | 说明 | 关键参数 |
|------|------|---------|
| LREmbed | 逻辑回归嵌入 | y, min_threshold |
| LGBMEmbed | LightGBM嵌入 | y, objective, importance_type |

## 分类 (classification)

| 类名 | 说明 | 关键参数 |
|------|------|---------|
| LGBMClassification | LightGBM | y, use_faster_predictor, weight（样本权重，长度=y） |
| XGBClassification | XGBoost（v0.2.21，sklearn API，objective 按类别数自动覆盖；实测 AUC 0.997） | y, native_init_params, native_fit_params |
| CatBoostClassification | CatBoost（v0.2.21，sklearn API，loss 自动 MultiClass/Logloss；实测 AUC 1.000） | y, native_init_params, native_fit_params |
| LogisticRegressionClassification | 逻辑回归 | label |
| SVMClassification | SVM | label |
| DecisionTreeClassification | 决策树 | label |
| RandomForestClassification | 随机森林 | y, n_estimators |
| KNeighborsClassification | KNN | label, n_neighbors |
| GaussianNBClassification | 高斯朴素贝叶斯 | label |
| MultinomialNBClassification | 多项式朴素贝叶斯 | label |
| BernoulliNBClassification | 伯努利朴素贝叶斯 | label |

## 回归 (regression)

| 类名 | 说明 | 关键参数 |
|------|------|---------|
| LGBMRegression | LightGBM | y, use_faster_predictor, weight（样本权重，长度=y） |
| XGBRegression | XGBoost（v0.2.21，sklearn API） | y, native_init_params, native_fit_params |
| CatBoostRegression | CatBoost（v0.2.21，sklearn API） | y, native_init_params, native_fit_params |
| LogisticRegression | 逻辑回归 | label |
| LinearRegression | 线性回归 | label |
| RidgeRegression | 岭回归 | label |
| RidgeCVRegression | 岭CV回归 | label |
| SVMRegression | SVM回归 | label |

## 集成学习 (ensemble)

| 类名 | 说明 | 关键参数 |
|------|------|---------|
| Parallel | 并行集成 | pipe_objects, drop_input_data |
| SeedAveraging | 同构模型多种子训练并平均预测（v0.2.5） | base_pipe(须绑定 y), n_seeds, seed_start, seed_param |
| PseudoLabelPipe | 伪标签半监督（v0.2.5） | base_pipe(须绑定 y), confidence, n_rounds, unlabeled |
| StackingClassification | 分类 OOF 堆叠（v0.2.7） | base_pipes(须绑定 y), meta_pipe(须绑定 y), cv |
| AugmentationPipe | 训练集数据增强后训练（v0.2.10）：smote/oversample/mixup/gaussian | base_pipe(须绑定 y), method, sampling_ratio, k_neighbors, alpha, noise_std |
| AdversarialValidationPipe | 对抗验证（v0.2.17，语料热度 60/25）：区分训练/测试分布，输出 adv_prob + shift_auc_ 偏移诊断（>0.7 显著偏移） | y(绑定), test_df(绑定), n_splits, drop_origin_cols |
| MultiSeedAveragingPipe | 多种子平均（v0.2.17，语料热度 32/15）：同配置多种子副本训练，预测/概率平均（方差缩减） | base_pipe(须绑定 y), seeds |
| PolynomialInteractionPipe | 多项式交互特征（v0.2.17，语料热度 27/13）：数值列两两乘积 `{a}_x_{b}`（树模型对乘法交互不敏感） | cols(>=2), drop_origin_cols |
| HillClimbingStackingClassification | 分类爬山法堆叠（v0.2.10）：逐类 StratifiedKFold+AUC 贪心加权 | y(绑定), eval_function("auc"), n_splits, precision |

## 验证工具 (validation，v0.2.7)

| 函数 | 说明 | 关键参数 |
|------|------|---------|
| group_kfold_eval | GroupKFold 分组防泄漏 CV 评估（同一实体不跨折） | build_model, x, y, groups, cv, task |
| audit_leakage | 数据泄漏审计（v0.2.18，第五波语料热度 80/34 全场最高）：目标泄漏(|corr|>阈值)/分布漂移(std 归一)/时间乱序/train-test 重复行四类检查，返回 warnings+suspect_cols | train_df, y, test_df, time_col, corr_threshold |
| audit_labels | 标签错误检测（v0.2.41，cleanlab 思路）：StratifiedKFold K 折 OOF 概率×类内自置信（阈值=类内均值），注入 12% 错标召回 0.944；suggested_labels margin=0.3 弱参考需人工复核 | df, y, pipe=callable(y_fold)工厂回调, n_splits |

## 预测后处理 (postprocess，v0.2.5)

| 类名 | 说明 | 关键参数 |
|------|------|---------|
| PredictionPostProcess | 预测列 clip/round/二值化/自定义映射，挂管道尾部 | cols, clip, threshold, round_digits, mapping |
| ThresholdOptimization | 二分类阈值优化（v0.2.17，语料热度 7/6）：验证集网格搜索 F1 最优阈值（默认 0.5 常非最优，实测 0.79→0.99） | col, y(绑定), metric("f1"/callable), grid |
| ConformalPrediction | 保形预测区间（v0.2.21）：校准集残差 (1-alpha) 分位数 → 输出 pred_lower/pred_upper，分布无关覆盖率保证（实测 alpha=0.1 覆盖 0.896） | col, y(绑定), alpha(0.1), drop_pred_col |

## 表格特征工程 (features，v0.2.5)

| 类名 | 说明 | 关键参数 |
|------|------|---------|
| GroupAggregateFeatures | 按 key 列 groupby 聚合回填(mean/std/min/max/median/count)，未见组回退全局值 | group_cols, agg_cols, stats, drop_key_cols, out_prefix |
| ClusterFeatures | KMeans/GMM 簇编号+距离特征（v0.2.7 加 GMM） | cols, n_clusters, method("kmeans"/"gmm"), add_cluster_id, add_distances |
| AnomalyScoreFeatures | IsolationForest 异常分数特征列（v0.2.7） | cols, n_estimators, contamination, out_prefix |
| QuantileClip | 分位数截断 Winsorize（自动上下界） | cols, lower, upper |
| LogTransform | log1p 变换（右偏分布） | cols |
| SqrtTransform | 平方根变换（计数/右偏） | cols |

## 特征选择扩展 (feature_selection，v0.2.5)

| 类名 | 说明 | 关键参数 |
|------|------|---------|
| NullImportanceFilter | 空重要性筛选：y 打乱训练得空分布，真实重要性 > 分位阈值才保留 | y, n_runs, percentile, task, native_init_params |
| RFEFilter | LGBM 重要性贪心后向消除 | y, n_features_to_select, task, step |

## 文本特征 (text_features，v0.2.5)

| 类名 | 说明 | 关键参数 |
|------|------|---------|
| TextTfidfSvd | 文本列 → TF-IDF → TruncatedSVD 压缩特征追加 | cols, n_components, tfidf_params, drop_origin_cols |
| TextStatsFeatures | 文本统计特征：长度/词数/数字占比/大写占比（v0.2.7） | cols, drop_origin_cols |
| TextEmbeddingPipe | 文本语义嵌入（v0.2.16）：transformers AutoModel mean pooling 句向量，L2 归一化，模型懒加载；补齐文本特征三板斧（统计→词袋→语义）。中英双模型实测：all-MiniLM-L6-v2 英文 384 维（相似句余弦 0.71 vs 无关 0.05）、bge-small-zh-v1.5 中文 512 维（0.78 vs 0.34） | cols, model_name(all-MiniLM-L6-v2/bge-small-zh), max_length, normalize |

## 超参搜索 (tuner，v0.2.5，需 optuna)

| 类名 | 说明 | 关键参数 |
|------|------|---------|
| OptunaTuner | Optuna 贝叶斯搜索 native_init_params，CV 评估后全量重训 | model_class, fixed_params(含 y), search_space, n_trials, cv, task |

## 表格神经网络 (nn，v0.2.6，需 torch)

| 类名 | 说明 | 关键参数 |
|------|------|---------|
| TabularMLPClassification | 数值标准化 + 类别 Embedding + MLP 分类，输出概率列(列名=类别标签) | y, cols, categorical_cols/numeric_cols(None=按 dtype 自动), embedding_dim, hidden_dims, dropout, epochs, batch_size, lr, random_state |
| TabularMLP.export_onnx | ONNX 导出（v0.2.21）：双输入 num_x/cat_x 动态 batch，onnxruntime 与 torch 一致（实测 6e-08）；无 cat 列时图仅 num_x，消费方按 session.get_inputs() 喂入 |
| TabularJEPA | 表格 JEPA 自监督预训练+微调（v0.2.32；v0.2.33 半监督两步 API pretrain→fit）：列遮蔽表征预测+EMA target+线性探测（冻结 trunk），继承 export_onnx/save/load；列名语义经 id2label 反查 | y(绑定), cols, hidden_dims, pretrain_epochs, epochs, jepa_ema |
| TextJEPAClassification | 文本 JEPA 句子分类（v0.2.35）：token 遮蔽 15%→encoder mean-pool→predictor 预测 EMA 完整句表征；bert-tiny CPU 可训 | pretrain(corpus)→fit(df, text_col, y) | model_id, mask_ratio, pretrain_epochs, epochs, lr, freeze_backbone |
| IJEPAClassification | 图像 JEPA 分类（v0.2.35）：patch 网格遮蔽 30%→CNN encoder→表征预测；VicReg 方差正则（collapse_weight=5.0）防表征塌缩；label 输出为原始标签值 | pretrain(images)→fit(images, y)→transform(image) | image_size, patch_size, mask_ratio, hidden_dims, collapse_weight |
| VJEPAClassification | 视频 JEPA 分类（v0.2.35）：随机帧遮蔽+帧级 CNN+时序 mean-pool→表征预测；同 VicReg 防塌缩 | pretrain(videos)→fit(videos, y)→transform(video) | frames, image_size, mask_ratio, collapse_weight |
| TabPFNClassification/Regression | 表格基础模型零训练推理（v0.2.37）：小表格（≤10k 行）SOTA；**label 编码 sorted**（classes_ 排序序勿 value_counts）；零训练无权重 save/load 存训练数据重放 | y(绑定), cols, device | tabpfn==2.0.9（勿装 10.5.0）；回归 ckpt 手动下载 |
| ChronosForecast | 时序基础模型 zero-shot forecast（v0.2.38）：Chronos T5 免训练冷启动（与 TSJEPA 训练式互补）；20 路采样均值+seed 确定性 | fit(ts_df)→transform(ts_df) | forecast_horizon, time_period, model_id, num_samples（chronos-forecasting==1.5.2 勿装 2.x） |
| TSJEPA | 时序 JEPA 自监督预训练+forecast（v0.2.31；v0.2.36 半监督两步 API pretrain→fit）：表征空间遮蔽预测 + EMA target encoder，下游接线性头；与 TFT/PatchTST 接口一致（TorchForecastMixin） | time_period, forecast_horizon, patch_len, stride, d_model, pretrain_epochs, epochs, ema_momentum |
| export_decision_onnx | 决策模型本体 ONNX 导出（v0.2.21）：laya agent.model 5 输入→logits/act（opset 14 必须），logits 6.7e-06 一致 | router, output_path, state, questions, model_name, opset_version(14) |
| TabularMLPRegression | 同上回归版，输出 pred_name 列 | 同上 + pred_name |

> 训练损失（v0.2.7）：`loss="ce"/"focal"`（focal 需 `focal_gamma`）、`class_weight={类别id: 权重}`；
> 支持软标签训练（`_train` 接受 2D 概率目标，供蒸馏使用）；v0.2.10 加 `label_smoothing`；
> v0.2.19 加 **early stopping**（第五波语料热度 44/21）：`early_stop_patience=2` 启用
> （划出 `eval_fraction` 验证集，patience 轮无改善停止并恢复最佳权重），默认关闭；
> LGBM 系 sample_weight 经 `native_fit_params={"sample_weight": ...}` 透传。

## OCR (ocr，五引擎矩阵)

| 类名 | 说明 |
|------|------|
| RapidOCRText | 轻量生产级文本识别（PaddleOCR 模型 ONNX 化，CPU 20-50ms，无框架依赖） |
| PaddleOCRText | PP-OCR 官方 SOTA 文本识别（需 paddlepaddle；py3.8 用 paddleocr==2.10.x） |
| PaddleOCRStructure | 版面分析 + 表格 HTML 解析 + to_markdown 阅读顺序转换 |
| VLDocumentParser | VLM 适配器：OpenAI 兼容视觉模型 API → Markdown（注意幻觉风险） |
| EasyOCRText | 原型级（80+ 语言，慢且精度上限低） |

> 详见 references/docs/12_ocr.md。

## LLM/决策模型 (llm，v0.2.12，类 Jev 生态)

| 类名 | 说明 | 关键参数 |
|------|------|---------|
| DecisionModelPipe | 类 Jev 决策模型 pipe：state + typed questions(choice/score/noul) → 校准概率，单次前向非自回归 | questions, backend("laya"/"service"), state_col, api_base, min_confidence |
| LoRAFineTuner | LoRA/QLoRA 微调接口：auto_adapt() 自动推断 target_modules（扫描全部投影层，兼容 GPT 系 Conv1D/ModernBERT/Qwen 系），train_sft/train_decision, load_adapter, merge_and_export | model_id, lora_rank, lora_alpha, use_qlora, local_path |
| DecisionSampleGenerator | 微调样本生成：带标签表格 → Jev 契约样本({"state","questions","answers"})，criteria 从数据派生(显式给出则为封闭空间)，split 可复现 | questions, text_col, random_state |
| DecisionModelServer | 服务化部署模板：把已装配的 DecisionModelPipe 暴露为 Jev 兼容 HTTP(POST /v1/systemone, GET /health)，与 service 后端客户端对偶；依赖 fastapi+uvicorn | pipe, build_app()/run(host, port) |
| DecisionModelEvaluator | 决策模型评估：choice 准确率/noul AUC/score MAE + **ECE 校准误差** + 置信度分桶；label_map 可部分覆盖(缺标签题 skipped) | questions, n_bins; evaluate(df, out, label_map) |
| TemperatureCalibrator | 温度缩放校准(标准 logit 参数化, T>1 降自信)：验证集数值梯度拟合 T 最小化 NLL，把过度自信概率拉回校准 | max_iter, lr; fit(probs, labels)/transform(probs)/get_params |

> 后端 "laya"：本地 `pip install laya`（421M/322M 非 AR 决策模型，CPU 可跑，Apache-2.0）；
> 后端 "service"：Jev 兼容 HTTP `POST {api_base}/v1/systemone`（Jeff-serve/laya serve/OneJev）。
> 环境约束：laya 真实推理需 py3.9+（transformers>=4.48 支持 ModernBERT）；py3.8 可用 service 后端或 mock。
> 微调依赖 peft（+bitsandbytes 可选 QLoRA）；<1B 模型 LoRA 单卡 8GB 可跑。

## TabNet 风格模型 (nn，v0.2.8，需 torch)

| 类名 | 说明 | 关键参数 |
|------|------|---------|
| TabNetClassification | sparsemax 稀疏特征选择 + 多步决策 + 输出聚合（简化实现，复用 MLP 管线） | y, n_d, n_a, n_steps, gamma + TabularMLP 通用参数 |
| TabNetRegression | 同上回归版，输出 pred_name 列 | 同上 |

> 未见类别/缺失自动映射到 id 0；权重随 save/load 持久化；transform 前强制 eval()。

## 目标编码增强 (encoding，v0.2.5)

TargetEncoding 新增：`smoothing_k`（标准平滑 (count*mean+k*global)/(count+k)）与
`cv`（>1 时 `fit_transform_oof(df)` 返回训练行折外编码，防目标泄漏；`transform` 始终用全量映射）。

## 扩展模块 (extend)

| 类名 | 说明 | 关键参数 |
|------|------|---------|
| Normalization | 高级归一化 | cols |
| MapValues | 值映射 | cols, map_detail |

## 性能优化 (perfopt)

| 类名 | 说明 | 关键参数 |
|------|------|---------|
| ReduceMemUsage | 内存优化，通过修改数据类型减少内存使用量 | skip_check_transform_type |
| Dense2Sparse | 稠密转稀疏，将稠密矩阵转换为稀疏矩阵 | - |

## 评估 (eval)

| 类名 | 说明 | 关键参数 |
|------|------|---------|
| Eval | 模型评估，使用SQL表达式对数据进行计算评估 | label, metrics, sql |

## Spark 与远程存储 (v0.2.8+)

| 能力 | 用法 | 约束 |
|------|------|------|
| transform_spark | `pipeline.transform_spark(spark_df)`（TablePipeLine 与任意单 pipe 均有） | 仅行级变换（TS 窗口类拒绝）；pyspark 懒导入（`pip install pyspark`）；lambda 参数需改模块级函数 |
| HDFS 模型文件 | `pipe.load("webhdfs://user@nn:9870/models/x.pkl")`；save 同理 | 经 fsspec；`webhdfs://`(REST,无 JVM) / `hdfs://`(pyarrow,需 JVM) / `memory://`(测试)；省写可用环境变量 WEBHDFS_HOST/PORT/USER |

> 单 pipe/pipeline 的 `save/load` 均走统一存储层（本地路径行为不变）。
> 分块等价性等验收见 `tests/test_spark_hdfs.py`。

## NLP 预处理 (nlp.preprocessing)

| 类名 | 说明 | 关键参数 |
|------|------|---------|
| PreprocessBase | 文本预处理基类，提供列选择的标准框架 | cols |
| Lower | 转小写，将所有英文字符转换为小写 | cols |
| Upper | 转大写，将所有英文字符转换为大写 | cols |
| RemoveDigits | 移除数字字符，从文本中移除所有数字字符 | cols |
| ReplaceDigits | 替换数字字符，将数字替换为指定字符 | cols, symbols |
| RemovePunctuation | 移除标点符号，从文本中移除所有标点符号 | cols |
| ReplacePunctuation | 替换标点 | cols |
| RemoveWhitespace | 删除空白 | cols |
| ExpandWhitespace | 展开空白 | cols |
| Replace | 替换 | old, new |
| RemoveStopWords | 删除停用词 | stop_words |
| ExtractKeyWords | 关键词提取 | topk |
| AppendKeyWords | 追加关键词 | topk |
| ExtractChineseWords | 中文分词 | cols |
| ExtractNGramWords | N-gram词 | n |
| ExtractJieBaWords | jieba分词 | cols |
| VocabIndex | 词汇索引 | vocab_size |
| ExtractJieBaWordsWithSentSplit | 分词+句子分割 | cols |
| VocabIndexWithSentSplit | 词汇索引+句子分割 | vocab_size |

## NLP 表示 (nlp.representation)

| 类名 | 说明 | 关键参数 |
|------|------|---------|
| BagOfWords | 词袋模型 | native_init_params |
| TFIDF | TF-IDF | native_init_params |
| Word2VecModel | Word2Vec | embedding_size, min_count |
| Doc2VecModel | Doc2Vec | embedding_size, min_count |
| FastTextModel | FastText | embedding_size, min_count |
| LdaTopicModel | LDA主题 | num_topics |
| LsiTopicModel | LSI主题 | num_topics |

## NLP 分类 (nlp.text_classification)

| 类名 | 说明 | 关键参数 |
|------|------|---------|
| TextCNNClassification | TextCNN | label, vocab_size |
| TextRNNClassification | TextRNN | label, vocab_size |
| HANClassification | HAN | label, vocab_size |

## NLP 回归 (nlp.text_regression)

| 类名 | 说明 | 关键参数 |
|------|------|---------|
| TextCNNRegression | TextCNN回归 | label, vocab_size |

## NLP 相似度 (nlp.similarity)

| 类名 | 说明 | 关键参数 |
|------|------|---------|
| FaissSimilarity | Faiss相似度 | search_top_k, create_index_param |
| ElasticSearchSimilarity | ES相似度 | index_name |

## 存储 (storage)

| 类名 | 说明 |
|------|------|
| LocalStorage | 本地文件存储 |
| FaissStorage | Faiss向量存储 |
| ElasticSearchStorage | ES存储 |
| HbaseStorage | HBase存储 |
| KafkaStorage | Kafka消息队列 |

## 策略 (strategy)

| 类名 | 说明 | 关键参数 |
|------|------|---------|
| HillClimbingStackingRegression | Hill Climbing + Stacking | y, eval_function, n_splits |
| AutoResidualRegression | 自动残差回归 | y |
| FactorStrategy | 因子策略 | - |
| VarRuler | 变异性规则 | - |
| LGBMRegressionLayers | LGBM回归层 | y, pred_name |
| FasterLgbSinglePredictor | 快速LGB单类预测 | model_path, input_names |
| ForestCache | 森林缓存 | - |
| TreeCache | 树缓存 | - |
| MathUtils | 数学工具 | - |
| LGBMRegression4Ruler | 用于VarRuler的LGBM | - |
| COLORS | 命令行颜色工具 | - |

## 工具 (utils)

| 类名 | 说明 |
|------|------|
| EvalFunction | 评估函数 |
| FasterLgbMulticlassPredictor | 快速LGB多类预测 |
| FasterLgbSinglePredictor | 快速LGB单类预测 |
| CpuMemDetector | CPU/内存检测 |
| PandasUtils | Pandas工具 |

## 诊断工具 (utils，本仓库扩展，实测见 tests/test_diag_tools.py)

| 函数 | 说明 | 关键参数 |
|------|------|---------|
| calc_psi | 两分布间 PSI（以 expected 分位数分箱），<0.1 稳定 / >0.25 显著漂移 | expected, actual, bins |
| calc_ks | KS 统计量及对应分数阈值，返回 {"ks", "ks_threshold"} | y_true, y_score |
| calc_lift | 按分数降序等频分箱的 Lift/增益表（bin/samples/bads/bad_rate/lift/cum_gain） | y_true, y_score, bins |
| prob2score | 概率转评分卡刻度（分数越高风险越低） | prob, base_score=600, pdo=20, base_odds=1/19 |
| resample | 类不平衡重采样，返回行对齐的 (x, y)；**须在构造 pipeline 前调用**（y 在构造时绑定） | x, y, method(oversample/undersample/smote), random_state |

## 校准 (calibration，本仓库扩展)

| 类名 | 说明 | 关键参数 |
|------|------|---------|
| IsotonicCalibrationPipe | 保序回归概率校准（按类别列 one-vs-rest 逐类） | y, cols, out_of_bounds="clip", null_fill=0.5 |

推荐用法（无偏）：主 pipeline 先 fit，再 `calib.fit(table.transform(x_val)); table.pipe(calib)`；
简便用法（有偏）：`IsotonicCalibrationPipe(y=y_train)` 直接挂入 pipeline 后统一 fit。

## 漂移监控 (drift，本仓库扩展)

| 类名 | 说明 | 关键参数 |
|------|------|---------|
| DriftMonitorPipe | 透传式逐列 PSI 监控，transform 后读 `last_psi_report_`/`last_drift_cols_`/`psi_history_` | cols(默认全部数值列), bins=10, psi_threshold=0.25 |

注意：pipe 的 `name` 默认是类对象而非字符串，检索用
`[m for m in pipeline.models if isinstance(m, DriftMonitorPipe)]` 或整数索引；
模型分数监控可传 `cols=[正类列名]` 挂在模型 pipe 之后。

## 时序预处理 (ts.preprocessing)

| 类名 | 说明 |
|------|------|
| FixTimeInput | 时间列解析/去重/排序 |
| DateFeatureExtract | 日期特征提取（year/month/weekday + sin/cos 周期编码） |
| TSFillNa | 时序感知填充（ffill/linear/value，组内不跨组） |
| TSDiff | 一阶差分（可逆，periods） |
| TSPctChange | 百分比变化（可逆） |
| TSLogReturn | 对数收益（可逆） |
| TSZScoreScaler | Z-Score 标准化（可逆，per_group） |
| TSMinMaxScaler | Min-Max 标准化（可逆，per_group） |
| TimeResample | 时间重采样（会改变行数） |
| TimeGapsFill | 时间网格补齐（会改变行数） |
| TSBoxCox | Box-Cox/Yeo-Johnson 幂变换（可逆，lambda 持久化） |

## 时序特征 (ts.features)

| 类名 | 说明 |
|------|------|
| LagFeature | 滞后特征（lags） |
| RollingFeature | 滚动统计（mean/std/min/max/skew/kurt，window/min_periods） |
| EWMAFeature | 指数加权移动平均（span/halflife） |
| ExpandingFeature | 累积扩展统计 |
| MovingAverageTrend | 移动平均趋势（center 可选） |
| SeasonalMean | 季节均值 profile（seasonal/deseasonal/both） |
| FourierFeature | 傅里叶周期特征（period, order） |
| RollingCorrCov | 双列滚动相关/协方差 |
| STLDecompose | STL 分解（trend/seasonal/resid） |
| FFTSpectralFeature | 滚动窗 FFT 频谱特征（v0.2.10）：power/domfreq/top-k 幅值 | cols, window, top_k |
| WaveletFeaturePipe | 滚动窗小波特征（v0.2.18，第五波语料热度 38/8）：多级小波分解能量占比（approx/detail_1..L），突变/非平稳敏感，与 FFT 互补；需 PyWavelets | cols, window, wavelet("db4"), levels |

## 时序统计模型 (ts.statistical)

| 类名 | 说明 |
|------|------|
| ArimaRegression | ARIMA（group_cols/time_col 分组；save/load 持久化模型对象） |
| SarimaRegression | SARIMA 季节性 |
| ArimaxRegression | ARIMAX（exog_cols 外生变量） |
| SarimaxRegression | SARIMAX 季节性 |
| GarchRegression | GARCH 波动率（arch） |

## 时序深度模型（需 torch）

| 模块 | 类名 |
|------|------|
| ts.deep_learning | NBeatsRegression, NHiTSRegression, DeepARRegression, GPRegression |
| ts.transformer | TFTRegression, InformerRegression, AutoformerRegression, FEDformerRegression, PatchTSTRegression, TimesNetRegression, iTransformerRegression |
| ts.state_space | DeepStateRegression, MambaRegression, LiquidS4Regression |
| ts.generative | VAERegression, NormalizingFlowRegression, DiffusionRegression |

> 深度模型面板分组用 `GroupForecast(model=..., group_cols=..., time_col=...)` 包装；save/load 持久化 state_dict；`transform_single` 输出首步预测。

## 时序工具 (ts.utils)

| 函数 | 说明 |
|------|------|
| split_time_series | 防泄漏切分（time_col/group_cols/test_size） |
| walk_forward_eval | 滚动回测（组内展开） |
| calc_adf / calc_kpss | 平稳性检验 |
| calc_acf_pacf | 自相关/偏自相关 |
| calc_mape / calc_smape / calc_mase | 评估指标 |
| calc_sample_entropy / calc_hurst | 复杂度/趋势持续性 |

## 核心基类

| 类名 | 说明 |
|------|------|
| PipeObjectBase | Pipe对象基类，所有Pipe的根基类 |
| TablePipeObjectBase | Table Pipe对象基类，表格数据处理基类，继承自PipeObjectBase |
| TablePipeLine | Table Pipeline，表格数据处理流水线 |
| NLPPipeline | NLP Pipeline，NLP任务处理流水线 |
| TSPipeLine | 时序 Pipeline，时序任务处理流水线 |
| NLPPipeObjectBase | NLP Pipe对象基类，继承自TablePipeObjectBase |
| GroupTSBase | 分组时序操作基类（组内排序/组键/写回） |
| GroupForecast | 分组预测包装器（每组独立拟合一份模型副本） |
| TorchForecastMixin | torch 预测模型 Mixin（权重持久化 + 单条推理） |
| PreprocessBase | 预处理基类，数据预处理基础类 |
| EncodingBase | 编码基类，特征编码基础类 |
| Decomposition | 降基基类，特征降维基础类 |
| FilterBase | 特征选择基类 |
| ClassificationBase | 分类基类，分类模型基础类 |
| RegressionBase | 回归基类，回归模型基础类 |

## AutoML

| 类名 | 说明 |
|------|------|
| AutoMLTab | AutoML主类 |
| AutoML | AutoML (新版) |
| LLMToolManager | LLM工具管理器 |
| LLMSessionManager | LLM会话管理器 |
| LLM | LLM基类 |
| OllamaLLM | Ollama模型 |
| SparkLLM | 讯飞Spark模型 |
| ZhiPuLLM | 智谱模型 |
| KimiLLM | 月之暗面模型（api_key 默认读 MOONSHOT_API_KEY 环境变量） |

## 监控 (core)

| 类名 | 说明 |
|------|------|
| Tracker | 训练监控：pipeline.fit(x, tracker=Tracker(...))，swanlab cloud/offline/disabled，未装自动 no-op |
| DriftMonitor | 线上漂移监控（v0.2.21）：对抗验证 shift_auc + 列级 std 漂移 + 质量门禁 → tracker 记录 + 告警回调；check() 返回报告，watch() 一次调用完成 | reference_df, tracker, alert_callback, shift_auc_max(0.7), drift_std_ratio(0.5) |
| ModelRegistry | 模型注册表（v0.2.21）：版本自增注册(完整 pickle 落盘)/production 指针+指标门禁(gate(metrics)->bool)/回滚/版本清单/production 保护删除 | registry_dir; register/set_production/load/rollback/list_versions |

## YOLO 视觉任务 (yolo)

| 类名 | 说明 |
|------|------|
| YOLOPipeObjectBase | YOLO Pipe 基类 |
| YOLODetection | 目标检测 |
| YOLOSegmentation | 实例分割 |
| YOLOClassification | 图像分类 |
| YOLOPose | 姿态估计 |
| YOLOOBB | 旋转目标检测 |
| YOLOTrain | 模型训练 |
| YOLOVal | 模型验证 |
| YOLOExport | 模型导出 |
| YOLOPipeline | YOLO Pipeline |

## OCR 任务 (ocr)

| 类名 | 说明 |
|------|------|
| OCRPipeObjectBase | OCR Pipe 基类 |
| EasyOCRText | 文本检测与识别 |
| OCRPipeLine | OCR Pipeline |
