# -*- coding: utf-8 -*-
"""
AdaptiveConformalForecast：时序自适应保形区间（ACI，v0.2.21 新增）。

Gibbs & Candès (2021) Adaptive Conformal Inference：分布漂移下静态
conformal 分位数 q 会失效（覆盖率偏离目标），ACI 在线更新失败率：

    err_t = 1(真实值 ∉ [pred_t − q_t, pred_t + q_t])
    alpha_{t+1} = clip(alpha_t + gamma * (alpha − err_t), alpha_min, 1)

预测落在区间外(err=1)时 alpha 下降 → q 上升（区间变宽）；落在区间内
(err=0)时 alpha 回升 → q 收窄——无需分布假设，对时序漂移自适应。

包装任意 forecast pipe（TSJEPA / ChronosForecast 等）：
    1. calibrate(pipe, ts_df)：滚窗生成 (context→forecast vs 真实) 残差
       → 初始 q0（split conformal 分位数）
    2. interval(pred_norm_stream)：逐点输出区间并在线更新

Example:
    >>> from easymlops.ts.chronos import ChronosForecast
    >>> from easymlops.ts.aci import AdaptiveConformalForecast
    >>> fpipe = ChronosForecast(forecast_horizon=7).fit(ts_df)
    >>> aci = AdaptiveConformalForecast(alpha=0.1, gamma=0.05)
    >>> aci.calibrate(fpipe, calib_df)      # 滚窗残差 → 初始 q
    >>> low, up = aci.interval(pred_point)  # 当前区间
    >>> aci.update(pred_point, y_true)      # 真实值到达后在线更新
"""

import math
import numpy as np
import pandas as pd

from easymlops.ts.core.pipe import PipeBase


class AdaptiveConformalForecast(PipeBase):
    """时序自适应保形区间（ACI）——在线更新失败率以适配分布漂移。

    Args:
        alpha: 目标失败率（区间目标覆盖率 1-alpha）
        gamma: ACI 学习率（err 反馈步长）
        alpha_min / alpha_max: alpha 的裁剪边界
        window: 滚动残差窗口大小（None 用全量历史）
        forecast_horizon: 预测步长（区间按 horizon 对齐逐点维护）
        output_col: 区间输出列前缀
    """

    def __init__(self, alpha=0.1, gamma=0.05, alpha_min=0.01, alpha_max=0.5,
                 window=200, forecast_horizon=7, output_col="aci",
                 input_cols=None, random_state=42, **kwargs):
        super().__init__(**kwargs)
        self.alpha = float(alpha)
        self.gamma = float(gamma)
        self.alpha_min = float(alpha_min)
        self.alpha_max = float(alpha_max)
        self.window = window
        self.forecast_horizon = int(forecast_horizon)
        self.output_col = output_col
        self.input_cols = input_cols
        self.random_state = int(random_state)
        # 在线状态
        self.alpha_t = float(alpha)     # 当前失败率（随在线反馈演化）
        self.residuals_ = []            # 历史残差（|y_true - pred|，逐点）
        self.q_t = None                 # 当前分位数
        self.err_count_ = 0
        self.step_count_ = 0
        # 框架字段
        self.input_col_names = None
        self.output_col_names = [self.output_col + "_lower",
                                 self.output_col + "_upper"]

    # ---- 内部 ----

    def _update_q(self):
        """按当前 alpha_t 从残差历史重算分位数 q。"""
        if not self.residuals_:
            return
        r = np.asarray(self.residuals_[-self.window:] if self.window
                       else self.residuals_, dtype=float)
        n = len(r)
        level = min(1.0, math.ceil((n + 1) * (1 - self.alpha_t)) / n)
        self.q_t = float(np.quantile(r, min(1.0, level)))

    def _observe(self, err):
        """ACI 核心：alpha 反馈更新。err=1(区间外)→alpha 降→q 升。"""
        self.step_count_ += 1
        self.err_count_ += int(err)
        self.alpha_t = float(np.clip(
            self.alpha_t + self.gamma * (self.alpha - err),
            self.alpha_min, self.alpha_max))
        self._update_q()

    def _collect_residuals(self, pipe, ts_df):
        """滚窗生成残差：对 ts_df 按 horizon 步进 forecast vs 真实。

        pipe 需提供 transform(ts_df 截止行) → 预测列（框架 forecast 契约）。
        """
        pred_col = None
        target = ts_df[pipe.input_cols[0]].values.astype(np.float32) \
            if getattr(pipe, "input_cols", None) else \
            ts_df[ts_df.columns[0]].values.astype(np.float32)
        n = len(target)
        h = self.forecast_horizon
        residuals = []
        start = max(getattr(pipe, "time_period", 60), 60)
        for end in range(start, n - h + 1, h):
            sub = ts_df.iloc[:end].copy()
            out = pipe.transform(sub)
            if pred_col is None:
                numeric = [c for c in out.columns
                           if np.issubdtype(out[c].dtype, np.number)]
                pred_col = numeric[0]
            pred = out[pred_col].values[:h]
            true = target[end:end + h][:len(pred)]
            residuals.extend(np.abs(true - pred).tolist())
        return residuals

    # ---- 框架接口 ----

    def fit(self, s: pd.DataFrame, pipe=None, **kwargs):
        """用包装 forecast pipe 在校准序列上滚窗生成初始残差与 q0。

        Args:
            s: 校准时序 DataFrame
            pipe: 已 fit 的 forecast pipe（TSJEPA/ChronosForecast 等）
        """
        if pipe is None:
            raise Exception("ACI fit requires a fitted forecast pipe")
        self.input_col_names = list(s.columns)
        residuals = self._collect_residuals(pipe, s)
        self.residuals_ = residuals
        self.alpha_t = self.alpha
        self._update_q()
        self.output_col_names = [self.output_col + "_lower",
                                 self.output_col + "_upper"]
        return self

    def interval(self, pred):
        """当前 q 下的区间。pred 可为标量或长度 h 的序列。

        Returns:
            (lower, upper)——与 pred 同形状
        """
        if self.q_t is None:
            raise Exception("ACI is not calibrated, call fit first")
        pred = np.asarray(pred, dtype=float)
        return pred - self.q_t, pred + self.q_t

    def update(self, pred, y_true):
        """真实值到达后的在线更新：判定 err → alpha 反馈 → q 重算。

        Args:
            pred: 点预测（标量或长度 h 序列）
            y_true: 对应真实值（同形状）
        Returns:
            当前 (lower, upper)——更新后的区间
        """
        pred = np.asarray(pred, dtype=float)
        y_true = np.asarray(y_true, dtype=float)
        # 逐点：残差入历史 + err 反馈（err 判定用更新前的 q_t——本步区间）
        for p, t in zip(pred.ravel(), y_true.ravel()):
            self.residuals_.append(abs(float(t) - float(p)))
            self._observe(1.0 if (t < p - self.q_t or t > p + self.q_t)
                          else 0.0)
        lower, upper = self.interval(pred)
        return lower, upper

    def transform(self, s: pd.DataFrame, pred=None, **kwargs) -> pd.DataFrame:
        """框架兼容入口：pred 提供时输出区间 DataFrame。"""
        lower, upper = self.interval(pred)
        return pd.DataFrame({self.output_col + "_lower": np.atleast_1d(lower),
                             self.output_col + "_upper": np.atleast_1d(upper)})

    def coverage_report(self):
        """在线覆盖率报告（经验覆盖率 vs 目标 1-alpha）。"""
        if self.step_count_ == 0:
            return {}
        return {"empirical_coverage": round(
                    1 - self.err_count_ / self.step_count_, 4),
                "target_coverage": round(1 - self.alpha, 4),
                "alpha_t": round(self.alpha_t, 4),
                "q_t": self.q_t, "steps": self.step_count_}

    def udf_get_params(self) -> dict:
        return {"alpha": self.alpha, "gamma": self.gamma,
                "alpha_min": self.alpha_min, "alpha_max": self.alpha_max,
                "window": self.window,
                "forecast_horizon": self.forecast_horizon,
                "output_col": self.output_col,
                "input_cols": self.input_cols,
                "random_state": self.random_state,
                "alpha_t": self.alpha_t, "q_t": self.q_t,
                "residuals": self.residuals_,
                "err_count": self.err_count_, "step_count": self.step_count_,
                "input_col_names": self.input_col_names}

    def udf_set_params(self, params: dict):
        self.alpha = params["alpha"]
        self.gamma = params["gamma"]
        self.alpha_min = params["alpha_min"]
        self.alpha_max = params["alpha_max"]
        self.window = params["window"]
        self.forecast_horizon = params["forecast_horizon"]
        self.output_col = params["output_col"]
        self.input_cols = params["input_cols"]
        self.random_state = params["random_state"]
        self.alpha_t = params["alpha_t"]
        self.q_t = params["q_t"]
        self.residuals_ = params["residuals"]
        self.err_count_ = params["err_count"]
        self.step_count_ = params["step_count"]
        self.input_col_names = params["input_col_names"]
        self.output_col_names = [self.output_col + "_lower",
                                 self.output_col + "_upper"]
