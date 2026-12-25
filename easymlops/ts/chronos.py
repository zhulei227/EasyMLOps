# -*- coding: utf-8 -*-
"""
ChronosForecast：时序基础模型 zero-shot forecast（v0.2.21 新增）。

基于 Amazon Chronos（T5 架构，时序 token 化的语言模型范式）：
  - **零训练**：fit 仅记录标准化参数与推理配置，模型权重为
    HF 内置缓存（amazon/chronos-t5-small，~130MB 首次自动下载）
  - transform：末窗 context → 20 路采样 → 均值 → 反标准化 → forecast
  - 与 TSJEPA（训练式表征预训练）互补：无标注/快速冷启动场景
    用 Chronos，有数据微调用 TSJEPA

约束：chronos-forecasting==1.5.2（torch>=2.0 / transformers>=4.48，
与框架 pin 兼容；**勿装 2.x**——要求 torch>=2.7 会毁环境）。

Example:
    >>> from easymlops.ts.chronos import ChronosForecast
    >>> pipe = ChronosForecast(forecast_horizon=7)
    >>> pipe.fit(ts_df)          # zero-shot, 无训练
    >>> out = pipe.transform(ts_df)
"""

import numpy as np
import pandas as pd
import torch

from easymlops.ts.core.pipe import PipeBase


class ChronosForecast(PipeBase):
    """时序基础模型 zero-shot forecast（Chronos，零训练）。"""

    def __init__(self, output_col="chronos_predict", input_cols=None,
                 forecast_horizon=7, time_period=120, model_id="amazon/chronos-t5-small",
                 num_samples=20, batch_size=8, random_state=42, **kwargs):
        super().__init__(**kwargs)
        self.output_col = output_col
        self.input_cols = input_cols
        self.forecast_horizon = int(forecast_horizon)
        self.time_period = int(time_period)
        self.model_id = model_id
        self.num_samples = int(num_samples)
        self.batch_size = int(batch_size)
        self.random_state = int(random_state)
        self.device = torch.device("cuda" if torch.cuda.is_available()
                                   else "cpu")
        self.pipeline = None
        self.data_mean = 0.0
        self.data_std = 1.0

    def fit(self, s: pd.DataFrame, **kwargs):
        """zero-shot：仅记录标准化参数与构建推理管道（无训练）。"""
        if self.input_cols is None or len(self.input_cols) == 0:
            numeric = s.select_dtypes(include=[np.number]).columns.tolist()
            self.input_cols = numeric[:1] if numeric else [s.columns[0]]
        target = s[self.input_cols[0]].values.astype(np.float32)
        self.data_mean = float(np.mean(target))
        self.data_std = float(np.std(target) + 1e-8)
        self.time_period = min(self.time_period, len(target))
        try:
            from chronos import ChronosPipeline
        except ImportError:
            raise Exception("ChronosForecast requires chronos-forecasting: "
                            "pip install chronos-forecasting==1.5.2")
        torch.manual_seed(self.random_state)
        self.pipeline = ChronosPipeline.from_pretrained(
            self.model_id, device_map=str(self.device),
            torch_dtype=torch.float32)
        # 框架字段（无 _after_fit_ 的非 forecast mixin 路线，显式设置）
        self.input_col_names = list(self.input_cols)
        self.output_col_names = [self.output_col]
        return self

    def _forecast(self, target_norm):
        """末窗 context → (forecast_horizon,) 反标准化预测。"""
        self.pipeline.model.eval()
        # 采样确定性: 每次 transform 重置种子（save/load 后结果一致）
        torch.manual_seed(self.random_state)
        with torch.no_grad():
            fcst = self.pipeline.predict(
                context=torch.tensor(np.asarray(target_norm[-self.time_period:],
                                                dtype=np.float32)),
                prediction_length=self.forecast_horizon,
                num_samples=self.num_samples)
        return fcst.numpy().mean(axis=0)[0]     # (horizon,) 采样均值

    def udf_transform(self, s: pd.DataFrame, **kwargs) -> pd.DataFrame:
        target = s[self.input_cols[0]].values.astype(np.float32)
        target_norm = (target - self.data_mean) / self.data_std
        pred_norm = self._forecast(target_norm)
        pred = pred_norm * self.data_std + self.data_mean
        return pd.DataFrame({self.output_col: pred})

    def udf_get_params(self) -> dict:
        return {"input_cols": self.input_cols,
                "forecast_horizon": self.forecast_horizon,
                "time_period": self.time_period,
                "model_id": self.model_id,
                "num_samples": self.num_samples,
                "batch_size": self.batch_size,
                "data_mean": self.data_mean, "data_std": self.data_std,
                "random_state": self.random_state,
                "output_col": self.output_col}

    def udf_set_params(self, params: dict):
        # 先恢复标量属性再重建管道（框架字段陷阱教训）
        self.input_cols = params["input_cols"]
        self.forecast_horizon = params["forecast_horizon"]
        self.time_period = params["time_period"]
        self.model_id = params["model_id"]
        self.num_samples = params["num_samples"]
        self.batch_size = params["batch_size"]
        self.data_mean = params["data_mean"]
        self.data_std = params["data_std"]
        self.random_state = params["random_state"]
        self.output_col = params["output_col"]
        from chronos import ChronosPipeline
        self.pipeline = ChronosPipeline.from_pretrained(
            self.model_id, device_map=str(self.device),
            torch_dtype=torch.float32)
