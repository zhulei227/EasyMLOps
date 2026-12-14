# -*- coding: utf-8 -*-
import math

import pandas as pd

from easymlops.table.core import *

dataframe_type = pd.DataFrame
dict_type = dict


class PredictionPostProcess(TablePipeObjectBase):
    """
    预测后处理 pipe（v0.2.5 新增）：挂在 Pipeline 尾部（或独立使用），对模型
    输出的预测列做 clip/round/二值化/自定义映射。Kaggle 优胜方案中标准的
    post-processing 环节（如把预测裁剪到业务合法区间、计数类比赛取整、概率
    二值化）。

    处理顺序（对每个目标列依次执行）：threshold 二值化 → clip 截断 →
    round 保留位数 → mapping 自定义映射。

    Args:
        cols: 要处理的列；None 表示全部输出列
        clip: (min, max) 元组，将列裁剪到该区间；None 不裁剪
        threshold: 二值化阈值，列值 > threshold 置 1 否则 0（如概率→标签）；None 不二值化
        round_digits: 保留小数位；None 不处理
        mapping: callable(pd.DataFrame) -> pd.DataFrame，最后的自定义映射；None 跳过
        **kwargs: 其他父类参数

    Example:
        >>> from easymlops.table.postprocess import PredictionPostProcess
        >>> pipeline.pipe(LGBMRegression(y=y_train)) \\
        ...     .pipe(PredictionPostProcess(clip=(0, None), round_digits=0))
    """

    def __init__(self, cols=None, clip=None, threshold=None, round_digits=None,
                 mapping=None, **kwargs):
        super().__init__(**kwargs)
        self.cols = cols
        self.clip = tuple(clip) if clip is not None else None
        self.threshold = threshold
        self.round_digits = round_digits
        self.mapping = mapping
        if self.clip is not None and len(self.clip) != 2:
            raise Exception("clip must be a (min, max) tuple")

    def _target_cols(self, columns):
        if self.cols is None:
            return list(columns)
        if isinstance(self.cols, str):
            return [self.cols]
        return [c for c in self.cols if c in columns]

    def _apply_column(self, series):
        if self.threshold is not None:
            series = (series > self.threshold).astype(float)
        if self.clip is not None:
            lo = self.clip[0] if self.clip[0] is not None else -float("inf")
            hi = self.clip[1] if self.clip[1] is not None else float("inf")
            series = series.clip(lo, hi)
        if self.round_digits is not None:
            series = series.round(self.round_digits)
        return series

    def udf_fit(self, s, **kwargs):
        return self

    def udf_transform(self, s: dataframe_type, **kwargs) -> dataframe_type:
        result = s.copy()
        for col in self._target_cols(result.columns):
            result[col] = self._apply_column(result[col])
        if self.mapping is not None:
            result = self.mapping(result)
        return result

    def udf_transform_single(self, s: dict_type, **kwargs) -> dict_type:
        for col in self._target_cols(s.keys()):
            if col in s:
                value = pd.Series([s[col]])
                s[col] = self._apply_column(value).iloc[0]
        if self.mapping is not None:
            s = self.mapping(s)
        return s


class ThresholdOptimization(TablePipeObjectBase):
    """
    二分类阈值优化（v0.2.17 新增，源自 Kaggle: threshold optimization）：
    在验证集上网格搜索使目标指标（默认 F1）最优的决策阈值，transform 时按
    该阈值把概率列二值化。Kaggle 榜单提升的标准 post-processing 环节
    （概率模型默认 0.5 阈值极少是 F1/AUC 意义下的最优）。

    Args:
        col: 概率列名（必填）
        y: 验证集真实标签（0/1，构造时绑定）
        metric: 优化目标，"f1"（默认）/ callable(y_true, y_pred)
        grid: 阈值网格，默认 np.arange(0.05, 0.96, 0.01)
        drop_origin_cols: 是否删除原概率列
        **kwargs: 其他父类参数

    Example:
        >>> from easymlops.table.postprocess import ThresholdOptimization
        >>> pipe = ThresholdOptimization(col="pred", y=val_labels)
        >>> pipe.fit(val_df)      # 拟合最优阈值
        >>> out = pipe.transform(pred_df)   # pred 列二值化
    """

    def __init__(self, col, y=None, metric="f1", grid=None,
                 drop_origin_cols=False, **kwargs):
        super().__init__(**kwargs)
        self.col = col
        self.y = None if y is None else pd.Series(y).reset_index(drop=True)
        self.metric = metric
        self.grid = list(grid) if grid is not None else \
            [round(t, 2) for t in np.arange(0.05, 0.96, 0.01)]
        self.drop_origin_cols = bool(drop_origin_cols)
        self.best_threshold_ = 0.5
        self.best_score_ = None

    def _score(self, y_true, y_pred):
        if callable(self.metric):
            return float(self.metric(y_true, y_pred))
        if self.metric == "f1":
            from sklearn.metrics import f1_score
            return float(f1_score(y_true, y_pred))
        raise Exception("metric must be 'f1' or a callable")

    def udf_fit(self, s: dataframe_type, **kwargs):
        if self.y is None:
            raise Exception("ThresholdOptimization requires y (validation labels) "
                            "bound at construction")
        probs = pd.to_numeric(s[self.col], errors="coerce").reset_index(drop=True)
        y_true = np.asarray(self.y, dtype=float)[:len(probs)]
        mask = probs.notna().values
        probs_v, y_v = probs.values[mask], y_true[mask]
        best_t, best_s = 0.5, -1.0
        for t in self.grid:
            score = self._score(y_v, (probs_v > t).astype(float))
            if score > best_s:
                best_s, best_t = score, t
        self.best_threshold_ = float(best_t)
        self.best_score_ = float(best_s)
        return self

    def udf_transform(self, s: dataframe_type, **kwargs) -> dataframe_type:
        result = s.copy()
        result[self.col] = (pd.to_numeric(result[self.col], errors="coerce")
                            .fillna(0.0) > self.best_threshold_).astype(float)
        if self.drop_origin_cols:
            pass   # 概率列已原地二值化, 保留列名
        return result

    def udf_transform_single(self, s: dict_type, **kwargs) -> dict_type:
        result = dict(s)
        if self.col in result:
            try:
                result[self.col] = float(float(result[self.col]) > self.best_threshold_)
            except (TypeError, ValueError):
                result[self.col] = 0.0
        return result

    def udf_get_params(self) -> dict_type:
        return {"col": self.col, "metric": self.metric, "grid": self.grid,
                "drop_origin_cols": self.drop_origin_cols,
                "best_threshold": self.best_threshold_,
                "best_score": self.best_score_}

    def udf_set_params(self, params: dict_type):
        self.col = params["col"]
        self.metric = params["metric"]
        self.grid = params["grid"]
        self.drop_origin_cols = params["drop_origin_cols"]
        self.best_threshold_ = params["best_threshold"]
        self.best_score_ = params["best_score"]


class ConformalPrediction(TablePipeObjectBase):
    """
    保形预测区间（v0.2.21 新增，split conformal）：在独立校准集上计算残差的
    (1-alpha) 分位数 q，transform 时输出预测区间 `[pred - q, pred + q]`——
    有限样本下提供分布无关的覆盖率保证（约 1-alpha 的真实值落入区间）。
    与 ThresholdOptimization/TemperatureCalibrator 同属"可信输出"层。

    Args:
        col: 模型预测列名
        y: 校准集真实标签（构造时绑定）
        alpha: 失败率（默认 0.1 → 区间覆盖约 90%）
        drop_pred_col: 是否保留原预测列（保留时可同时输出点估计）
        **kwargs: 其他父类参数

    Example:
        >>> from easymlops.table.postprocess import ConformalPrediction
        >>> cp = ConformalPrediction(col="pred", y=calib_labels, alpha=0.1)
        >>> cp.fit(calib_df)                    # 拟合残差分位数
        >>> out = cp.transform(test_pred_df)    # 追加 pred_lower/pred_upper
    """

    def __init__(self, col, y=None, alpha=0.1, drop_pred_col=False, **kwargs):
        super().__init__(**kwargs)
        self.col = col
        self.y = None if y is None else pd.Series(y).reset_index(drop=True)
        self.alpha = float(alpha)
        if not 0.0 < self.alpha < 1.0:
            raise Exception("alpha must be in (0, 1)")
        self.drop_pred_col = bool(drop_pred_col)
        self.q_ = None

    def udf_fit(self, s: dataframe_type, **kwargs):
        if self.y is None:
            raise Exception("ConformalPrediction requires y (calibration labels) "
                            "bound at construction")
        pred = pd.to_numeric(s[self.col], errors="coerce").reset_index(drop=True)
        y_true = np.asarray(self.y, dtype=float)[:len(pred)]
        mask = pred.notna().values
        residuals = np.abs(y_true[mask] - pred.values[mask])
        # split conformal: ceil((n+1)(1-alpha))/n 分位数
        n = len(residuals)
        level = min(1.0, math.ceil((n + 1) * (1 - self.alpha)) / n)
        self.q_ = float(np.quantile(residuals, level))
        return self

    def udf_transform(self, s: dataframe_type, **kwargs) -> dataframe_type:
        if self.q_ is None:
            raise Exception("ConformalPrediction is not fitted")
        result = s.copy()
        pred = pd.to_numeric(result[self.col], errors="coerce")
        result["{}_lower".format(self.col)] = pred - self.q_
        result["{}_upper".format(self.col)] = pred + self.q_
        if self.drop_pred_col:
            result = result.drop(columns=[self.col])
        return result

    def udf_transform_single(self, s: dict_type, **kwargs) -> dict_type:
        result = dict(s)
        try:
            pred = float(s[self.col])
        except (KeyError, TypeError, ValueError):
            return result
        result["{}_lower".format(self.col)] = pred - self.q_
        result["{}_upper".format(self.col)] = pred + self.q_
        if self.drop_pred_col:
            result.pop(self.col, None)
        return result

    def udf_get_params(self) -> dict_type:
        return {"col": self.col, "alpha": self.alpha,
                "drop_pred_col": self.drop_pred_col, "q": self.q_}

    def udf_set_params(self, params: dict_type):
        self.col = params["col"]
        self.alpha = params["alpha"]
        self.drop_pred_col = params["drop_pred_col"]
        self.q_ = params["q"]
