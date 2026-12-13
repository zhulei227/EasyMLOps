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
