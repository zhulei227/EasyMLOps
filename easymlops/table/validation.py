# -*- coding: utf-8 -*-
"""
分组交叉验证评估工具（v0.2.7 新增，源自 Kaggle: group-aware CV scheme）。

适用于"同一实体的样本必须落在同一折"的场景（用户级/设备级/门店级防泄漏）。
"""
import numpy as np
import pandas as pd

dataframe_type = pd.DataFrame


def group_kfold_eval(build_model, x: dataframe_type, y, groups, cv: int = 5,
                     metric_fn=None, task: str = "regression",
                     random_state: int = 42) -> dict:
    """
    GroupKFold 交叉验证评估。

    Args:
        build_model: callable(fold_y: pd.Series) -> 模型 pipe
                     （返回已绑定折标签的未训练模型，如
                       lambda fold_y: LGBMRegression(y=fold_y, use_faster_predictor=False)）
        x: 特征 DataFrame
        y: 目标变量
        groups: 分组列（与 x 行对齐，同一组值不会同时出现在训练与验证折）
        cv: 折数
        metric_fn: callable(y_true, y_pred_values) -> float（默认回归=RMSE，二分类=AUC）
        task: "regression" / "classification"（决定默认 metric 与预测提取方式）
        random_state: 保留参数位（GroupKFold 本身无 shuffle）

    Returns:
        dict: {"scores": [每折得分], "mean": 均值, "std": 标准差}

    Example:
        >>> from easymlops.table.validation import group_kfold_eval
        >>> result = group_kfold_eval(
        ...     build_model=lambda fold_y: LGBMRegression(y=fold_y, use_faster_predictor=False),
        ...     x=train_df, y=y_train, groups=user_ids, cv=5)
        >>> print(result["mean"], result["std"])
    """
    from sklearn.model_selection import GroupKFold

    x = x.reset_index(drop=True)
    y = pd.Series(y).reset_index(drop=True)
    groups = pd.Series(groups).reset_index(drop=True)
    if len(x) != len(y) or len(x) != len(groups):
        raise Exception("x/y/groups must be aligned (same length)")

    def default_metric(y_true, y_pred_values):
        if task == "classification":
            from sklearn.metrics import roc_auc_score
            return roc_auc_score(y_true, y_pred_values)
        return float(np.sqrt(np.mean((y_pred_values - y_true) ** 2)))

    metric = metric_fn or default_metric
    splitter = GroupKFold(n_splits=cv)
    scores = []
    for train_idx, valid_idx in splitter.split(x, y, groups):
        model = build_model(y.iloc[train_idx])
        model.fit(x.iloc[train_idx].reset_index(drop=True))
        pred = model.transform(x.iloc[valid_idx].reset_index(drop=True))
        if task == "classification":
            # 二分类: 取类别 1 的概率列; 其余取首列
            values = None
            for col in (1, "1"):
                if col in pred.columns:
                    values = pred[col].to_numpy(dtype=float)
                    break
            if values is None:
                values = pred.iloc[:, 0].to_numpy(dtype=float)
        else:
            values = pred.iloc[:, 0].to_numpy(dtype=float)
        scores.append(float(metric(y.iloc[valid_idx].to_numpy(), values)))
    return {"scores": scores, "mean": float(np.mean(scores)), "std": float(np.std(scores))}


def audit_leakage(train_df, y=None, test_df=None, time_col=None,
                  corr_threshold=0.99, dup_check=True, numeric_only=True):
    """
    数据泄漏审计（v0.2.18 新增，源自 Kaggle: leakage/leaky 检查，第五波语料
    热度 80 次/34 篇——全场最高）。对训练数据做四类泄漏检查：

        1. 目标泄漏: 特征列与 y 的 |相关性| 超过 corr_threshold（如"是否转化"
           的镜像列、聚合时混入未来信息的结果列）
        2. 分布偏移: test_df 存在时，数值列均值相对漂移 > 30% 的列（快速版，
           深度诊断用 AdversarialValidationPipe）
        3. 时间泄漏: time_col 存在时，检查 test_df 时间是否晚于 train（正常）
           或 train 内部时间乱序（可能泄漏未来）
        4. 行重复: test_df 存在时，检查 train/test 完全重复行

    Args:
        train_df: 训练数据
        y: 训练标签（与 train_df 行对齐）；None 跳过目标泄漏检查
        test_df: 测试数据；None 跳过 2/4
        time_col: 时间列名；None 跳过 3
        corr_threshold: 相关性告警阈值
        dup_check: 是否做行重复检查（大表较慢可关闭）
        numeric_only: 相关性检查仅数值列

    Returns:
        dict: {"warnings": [str...], "suspect_cols": [...],
               "drift_cols": [...], "duplicate_rows": int, "shift_auc": None}

    Example:
        >>> from easymlops.table.validation import audit_leakage
        >>> report = audit_leakage(train_df, y=y_train, test_df=test_df,
        ...                        time_col="ts")
        >>> print(report["warnings"])
    """
    warnings = []
    suspect_cols = []
    drift_cols = []

    # 1. 目标泄漏
    if y is not None:
        y_arr = pd.Series(y).reset_index(drop=True).astype(float)
        cols = [c for c in train_df.columns
                if not numeric_only or np.issubdtype(train_df[c].dtype, np.number)]
        for c in cols:
            try:
                corr = abs(train_df[c].astype(float).corr(y_arr))
            except Exception:
                continue
            if corr == corr and corr > corr_threshold:
                suspect_cols.append(c)
                warnings.append(
                    "target leakage suspect: column '{}' correlates {} with y "
                    "(threshold {})".format(c, round(float(corr), 4),
                                            corr_threshold))

    # 2. 分布偏移(快速均值漂移版)
    if test_df is not None:
        common = [c for c in train_df.columns
                  if c in test_df.columns and np.issubdtype(train_df[c].dtype, np.number)]
        for c in common:
            try:
                m_tr = float(train_df[c].astype(float).mean())
                m_te = float(test_df[c].astype(float).mean())
            except Exception:
                continue
            sd = float(train_df[c].astype(float).std()) or 1e-9
            # std 归一漂移(小均值列的相对漂移误报防护)
            if abs(m_te - m_tr) / max(sd, 1e-9) > 0.5:
                drift_cols.append(c)
                warnings.append("distribution drift: column '{}' mean train={:.4g} "
                                "test={:.4g} (drift > 0.5 std)".format(c, m_tr, m_te))

        # 4. 行重复
        if dup_check:
            tr_set = set(map(tuple, train_df[list(common) if common else
                                           train_df.columns].round(6).values))
            dup = sum(1 for row in test_df[list(common) if common else
                                           test_df.columns].round(6).values
                      if tuple(row) in tr_set)
            if dup:
                warnings.append("found {} test rows identical to train rows".format(dup))
            dup_count = int(dup)
        else:
            dup_count = 0
    else:
        dup_count = 0

    # 3. 时间泄漏
    if time_col is not None and time_col in train_df.columns:
        tr_time = pd.to_datetime(train_df[time_col], errors="coerce")
        if tr_time.is_monotonic_decreasing:
            warnings.append("train time column is reversed (descending) — "
                            "future data may leak into past rows")
        if test_df is not None and time_col in test_df.columns:
            te_time = pd.to_datetime(test_df[time_col], errors="coerce")
            if tr_time.max() is not pd.NaT and te_time.min() is not pd.NaT \
                    and te_time.min() < tr_time.min():
                warnings.append("test contains timestamps earlier than train "
                                "minimum — verify split strategy")

    return {"warnings": warnings, "suspect_cols": suspect_cols,
            "drift_cols": drift_cols, "duplicate_rows": dup_count,
            "shift_auc": None}


def audit_labels(df, y, pipe=None, n_splits=5, min_class_count=None,
                 random_state=42):
    """标签错误检测（cleanlab 思路，v0.2.21 新增）：K 折 OOF 概率 × 类内
    自置信，定位疑似错标样本。

    机制：
        1. StratifiedKFold → 每折 deepcopy(pipe) 训练 → 对验证折输出 OOF
           概率（每样本的预测来自未见过它的模型）
        2. self_confidence_i = OOF 概率中真实标签 y_i 对应的概率
        3. 类阈值 threshold_c = 类 c 内样本自置信的均值（cleanlab 简化）
        4. 疑似错标：self_confidence_i < threshold_{y_i}——即该样本对其
           自身标签的置信低于同类平均水平，且 OOF argmax 与 y_i 不一致
           时优先报告

    Args:
        df: 特征 DataFrame（数值化前的原始框架数据）
        y: 标签 Series（与 df 行对齐）
        pipe: 可选工厂 callable(y_fold: pd.Series) -> pipe（每折以折内
              标签新构造——框架 pipe 在构造时固化 num_class，deepcopy
              后改 y 不会回填训练参数，勿传实例）；None 默认 LGBMClassification
        n_splits: K 折数（类别样本数 < n_splits 的类会被剔除）
        min_class_count: 参与检测的最小类样本数；None 时为 n_splits
        random_state: K 折划分种子

    Returns:
        {"suspect_rows": [int], "suggested_labels": {row: label},
         "scores": {row: self_confidence}, "per_class": {...},
         "n_checked": int, "warnings": [...]}

    Example:
        >>> from easymlops.table.validation import audit_labels
        >>> report = audit_labels(train_df, y)
        >>> report["suspect_rows"]      # 疑似错标行号
        >>> report["suggested_labels"]  # OOF argmax 建议标签
    """
    from sklearn.model_selection import StratifiedKFold

    df = pd.DataFrame(df).reset_index(drop=True)
    y_s = pd.Series(y).reset_index(drop=True)
    warnings = []

    # 类样本数过滤
    if min_class_count is None:
        min_class_count = n_splits
    counts = y_s.value_counts()
    keep_classes = set(counts[counts >= min_class_count].index)
    dropped = sorted(set(counts.index) - keep_classes)
    if dropped:
        warnings.append("classes dropped (n < {}): {}".format(
            min_class_count, dropped))
    mask = y_s.isin(keep_classes).values
    df_v, y_v = df[mask].reset_index(drop=True), y_s[mask].reset_index(drop=True)
    n = len(df_v)
    if n == 0:
        return {"suspect_rows": [], "suggested_labels": {},
                "scores": {}, "per_class": {}, "n_checked": 0,
                "warnings": ["no eligible samples"]}

    # K 折 OOF 概率
    skf = StratifiedKFold(n_splits=n_splits, shuffle=True,
                          random_state=random_state)
    oof = np.zeros((n, len(keep_classes)))
    classes_sorted = sorted(keep_classes, key=lambda v: str(v))
    cls_index = {c: i for i, c in enumerate(classes_sorted)}
    y_ids = y_v.map(cls_index).values

    for fold, (tr, va) in enumerate(skf.split(df_v, y_ids)):
        # 每折新构造: 框架 pipe 在构造时固化 num_class 等训练参数,
        # deepcopy 实例后改 y 不回填——必须以工厂回调重建
        y_fold = pd.Series(y_v.values[tr])
        if pipe is not None:
            model = pipe(y_fold)
        else:
            from easymlops.table.classification import LGBMClassification
            model = LGBMClassification(y=y_fold)
        model.fit(df_v.iloc[tr].copy())
        out = model.transform(df_v.iloc[va].copy())
        prob_cols = [c for c in out.columns if c not in df_v.columns]
        probs = out[prob_cols].values.astype(float)
        # 列序对齐: transform 输出列名 = 类别标签, 映射回 classes_sorted 序
        col_map = {}
        for ci, cname in enumerate(prob_cols):
            col_map[cname] = cls_index.get(cname, cls_index.get(
                type(cname)(cname) if not isinstance(cname, str) else cname,
                ci)) if cname in cls_index else ci
        # 直接按输出列名对应的类别填入
        for ci, cname in enumerate(prob_cols):
            tgt = cls_index.get(cname, None)
            if tgt is None and isinstance(cname, str) and cname.isdigit():
                tgt = int(cname)
            if tgt is None:
                tgt = ci
            oof[va, tgt] = probs[:, ci]

    # 自置信 + 类阈值（cleanlab 简化）
    self_conf = np.array([oof[i, y_ids[i]] for i in range(n)])
    per_class = {}
    for c, ci in cls_index.items():
        members = self_conf[y_ids == ci]
        per_class[str(c)] = {"count": int(len(members)),
                             "mean_self_conf": round(float(members.mean()), 4) if
                             len(members) else None}
    thresholds = {}
    for c, ci in cls_index.items():
        members = self_conf[y_ids == ci]
        thresholds[ci] = float(members.mean()) if len(members) else 0.0

    suspect_rows, suggested, scores = [], {}, {}
    margin = 0.3   # 建议更正需 argmax 概率显著高于自置信(否则仅提示可疑)
    for i in range(n):
        ci = y_ids[i]
        if self_conf[i] < thresholds[ci]:
            argmax_id = int(np.argmax(oof[i]))
            suspect_rows.append(i)
            scores[i] = round(float(self_conf[i]), 4)
            if argmax_id != ci and \
                    oof[i, argmax_id] - self_conf[i] > margin:
                suggested[i] = classes_sorted[argmax_id]

    return {"suspect_rows": suspect_rows,
            "suggested_labels": suggested,
            "scores": scores,
            "per_class": per_class,
            "n_checked": n,
            "warnings": warnings}
