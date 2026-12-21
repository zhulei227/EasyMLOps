# -*- coding: utf-8 -*-
"""
TSJEPA：时序 JEPA 自监督预训练 + 下游预测（v0.2.21 新增）。

Joint-Embedding Predictive Architecture（LeCun 路线）的时序版：
  - Phase 1 自监督预训练：窗口内 context patches 的表征经轻量 predictor
    预测被遮蔽尾部 patches 的表征（在【表征空间】算 MSE，非像素重建），
    target encoder 为 context encoder 的 EMA 影子（stop-gradient）
  - Phase 2 下游微调：EMA encoder 权重 + 线性 forecast 头做监督预测
  - 下游接口与 TFTRegression/PatchTSTRegression 一致（TorchForecastMixin），
    自动获得权重持久化、单条流式推理

依赖: torch（纯 torch 实现，无新依赖）。

Example:
    >>> from easymlops.ts.jepa import TSJEPA
    >>> pipe = TSJEPA(time_period=64, forecast_horizon=7,
    ...               pretrain_epochs=10, epochs=20)
    >>> pipe.fit(ts_df)
    >>> out = pipe.transform(ts_df)   # forecast_horizon 行预测
"""

import pandas as pd
import numpy as np
import torch
import torch.nn as nn
import math

from easymlops.ts.core.pipe import PipeBase
from easymlops.ts.core.torch_base import TorchForecastMixin


class TSJEPA(TorchForecastMixin, PipeBase):
    """时序 JEPA 自监督预训练 + 下游 forecast。

    Args:
        output_col: 输出列名
        input_cols: 输入列名；None 取首个数值列
        time_period: 时间窗口大小
        forecast_horizon: 预测步数
        patch_len: patch 长度
        stride: patch 步长
        d_model: 模型维度
        nhead: 注意力头数
        num_layers: encoder 层数
        pretrain_epochs: 自监督 JEPA 预训练轮数
        epochs: 下游 forecast 微调轮数
        ema_momentum: target encoder EMA 动量（0-1，越大越慢）
        lr: 下游学习率
        pretrain_lr: 预训练学习率
    """

    def __init__(self, output_col="jepa_predict", input_cols=None,
                 time_period=64, forecast_horizon=7,
                 patch_len=16, stride=8,
                 d_model=64, nhead=4, num_layers=2,
                 pretrain_epochs=10, epochs=30,
                 ema_momentum=0.99, lr=1e-3, pretrain_lr=1e-3,
                 dropout=0.1, **kwargs):
        super().__init__(**kwargs)
        self.output_col = output_col
        self.input_cols = input_cols
        self.time_period = time_period
        self.forecast_horizon = forecast_horizon
        self.patch_len = patch_len
        self.stride = stride
        self.d_model = d_model
        self.nhead = nhead
        self.num_layers = num_layers
        self.pretrain_epochs = pretrain_epochs
        self.epochs = epochs
        self.ema_momentum = float(ema_momentum)
        self.lr = lr
        self.pretrain_lr = pretrain_lr
        self.dropout = dropout
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.model = None
        self.ema_model = None
        self.pretrain_losses_ = []
        self._jepa_pretrained_state = None
        self._jepa_pretrain_losses_ = []

    # ---- 组件 ----

    def _build_encoder(self):
        """context/target encoder: patch 投影 + TransformerEncoder + mean 池化。"""

        class _Encoder(nn.Module):
            def __init__(self, patch_len, d_model, nhead, num_layers, dropout):
                super().__init__()
                self.patch_len = patch_len
                self.proj = nn.Linear(patch_len, d_model)
                self.pos = nn.Parameter(torch.zeros(1, 512, d_model))
                layer = nn.TransformerEncoderLayer(
                    d_model, nhead, dim_feedforward=d_model * 4,
                    dropout=dropout, batch_first=True)
                self.blocks = nn.TransformerEncoder(layer, num_layers)
                self.norm = nn.LayerNorm(d_model)

            def forward(self, x):
                # x: (B, L) -> (B, N, patch_len) -> (B, N, d_model)
                patches = x.unfold(1, self.patch_len, self.patch_len)
                h = self.proj(patches)
                h = h + self.pos[:, :h.size(1), :]
                h = self.blocks(h)
                return self.norm(h.mean(dim=1))   # (B, d_model)

        return _Encoder(self.patch_len, self.d_model, self.nhead,
                        self.num_layers, self.dropout)

    def _build_predictor(self):
        """轻量 predictor: 表征空间映射（I-JEPA 风格窄 MLP）。"""
        return nn.Sequential(
            nn.Linear(self.d_model, self.d_model),
            nn.GELU(),
            nn.Linear(self.d_model, self.d_model))

    def _ema_update(self):
        """target encoder ← momentum × target + (1-m) × context。"""
        with torch.no_grad():
            d = self.ema_model.state_dict()
            for k, v in self.model.state_dict().items():
                d[k].mul_(self.ema_momentum).add_(v, alpha=1 - self.ema_momentum)
            self.ema_model.load_state_dict(d)

    # ---- 数据 ----

    def _windowize(self, target_norm):
        """滑窗 -> (X, y)。X: (N, time_period) 序列; y: (N, forecast_horizon)。"""
        X, y = [], []
        for i in range(len(target_norm) - self.time_period - self.forecast_horizon):
            X.append(target_norm[i:i + self.time_period])
            y.append(target_norm[i + self.time_period:
                                 i + self.time_period + self.forecast_horizon])
        return (np.array(X, dtype=np.float32),
                np.array(y, dtype=np.float32))

    # ---- 主流程 ----

    def pretrain(self, ts_df: pd.DataFrame):
        """半监督两步 API：无标注时序上跑 JEPA 自监督预训练。

        之后调用 fit() 时自动迁移 EMA 权重（跳过 fit 内部预训练）。
        Returns:
            self
        """
        self.device = torch.device("cuda" if torch.cuda.is_available()
                                   else "cpu")
        if self.input_cols is None or len(self.input_cols) == 0:
            numeric_cols = ts_df.select_dtypes(include=[np.number]).columns.tolist()
            self.input_cols = numeric_cols[:1] if numeric_cols \
                else [ts_df.columns[0]]
        target = ts_df[self.input_cols[0]].values.astype(np.float32)
        self.data_mean = np.mean(target)
        self.data_std = np.std(target) + 1e-8
        target_norm = (target - self.data_mean) / self.data_std
        self.time_period = min(self.time_period,
                               len(target_norm) - self.forecast_horizon)
        X, _ = self._windowize(target_norm)
        X_tensor = torch.FloatTensor(X).to(self.device)

        self.model = self._build_encoder().to(self.device)
        self.ema_model = self._build_encoder().to(self.device)
        self.ema_model.load_state_dict(self.model.state_dict())
        predictor = self._build_predictor().to(self.device)
        L = X_tensor.shape[1]
        pl = self.patch_len
        if L < 2 * pl:
            self.pretrain_losses_ = []
        else:
            ctx_len = min(max(pl, int(L * 0.75)), L - pl)
            pre_opt = torch.optim.AdamW(
                list(self.model.parameters()) +
                list(predictor.parameters()), lr=self.pretrain_lr)
            self.pretrain_losses_ = []
            self.model.train()
            predictor.train()
            for ep in range(self.pretrain_epochs):
                pre_opt.zero_grad()
                s_ctx = self.model(X_tensor[:, :ctx_len])
                with torch.no_grad():
                    s_tgt = self.ema_model(X_tensor[:, ctx_len:])
                loss = nn.functional.mse_loss(predictor(s_ctx), s_tgt)
                loss.backward()
                pre_opt.step()
                self._ema_update()
                self.pretrain_losses_.append(float(loss.detach()))
        # EMA 权重缓存（fit 时迁移）
        self._jepa_pretrained_state = {k: v.cpu().clone()
                                       for k, v in
                                       self.ema_model.state_dict().items()}
        self._jepa_pretrain_losses_ = list(self.pretrain_losses_)
        return self

    def udf_fit(self, s: pd.DataFrame, **kwargs):
        from easymlops.core.tracker import pop_tracker
        tracker = pop_tracker(kwargs)

        if self.input_cols is None or len(self.input_cols) == 0:
            numeric_cols = s.select_dtypes(include=[np.number]).columns.tolist()
            self.input_cols = numeric_cols[:1] if numeric_cols else [s.columns[0]]

        target = s[self.input_cols[0]].values.astype(np.float32)
        self.data_mean = np.mean(target)
        self.data_std = np.std(target) + 1e-8
        target_norm = (target - self.data_mean) / self.data_std
        self.time_period = min(self.time_period,
                               len(target_norm) - self.forecast_horizon)

        X, y = self._windowize(target_norm)
        X_tensor = torch.FloatTensor(X).to(self.device)
        y_tensor = torch.FloatTensor(y).to(self.device)

        # ============ Phase 1: JEPA 自监督预训练 ============
        self.model = self._build_encoder().to(self.device)
        self.ema_model = self._build_encoder().to(self.device)
        self.ema_model.load_state_dict(self.model.state_dict())
        if getattr(self, "_jepa_pretrained_state", None) is not None:
            # 半监督两步 API: pretrain() 已跑过自监督, 直接迁移 EMA 权重
            self.model.load_state_dict({k: v.to(self.device)
                                        for k, v in
                                        self._jepa_pretrained_state.items()})
            self.pretrain_losses_ = self._jepa_pretrain_losses_
            # ============ Phase 2: 下游 forecast 微调 ============
            head = nn.Linear(self.d_model,
                             self.forecast_horizon).to(self.device)
            opt = torch.optim.AdamW(list(self.model.parameters()) +
                                    list(head.parameters()), lr=self.lr)
            self.model.train()
            head.train()
            for ep in range(self.epochs):
                opt.zero_grad()
                out = head(self.model(X_tensor))
                loss = nn.functional.mse_loss(out, y_tensor)
                loss.backward()
                opt.step()
                if tracker is not None:
                    tracker.log({"loss": float(loss.detach())}, step=ep + 1)
            self.model.eval()
            self.head = head.eval()

            class _Inference(nn.Module):
                def __init__(s, encoder, hd):
                    super().__init__()
                    s.encoder = encoder
                    s.hd = hd

                def forward(s, x):
                    return s.hd(s.encoder(x.squeeze(-1)))

            self.inference_model = _Inference(self.model, self.head)
            self._after_fit_(target_norm)
            return self
        for p in self.ema_model.parameters():
            p.requires_grad_(False)
        predictor = self._build_predictor().to(self.device)

        # context: 前 75% patches; target: 后 25% patches（表征空间遮蔽预测）
        L = X_tensor.shape[1]
        pl = self.patch_len
        if L < 2 * pl:
            # 窗口不足以切出两段完整 patch → 跳过预训练（表征随机初始化）
            self.pretrain_losses_ = []
            self.model.load_state_dict(self.ema_model.state_dict())
            return
        ctx_len = min(max(pl, int(L * 0.75)), L - pl)   # 保证 target 段 >= patch_len
        pre_opt = torch.optim.AdamW(
            list(self.model.parameters()) + list(predictor.parameters()),
            lr=self.pretrain_lr)
        self.pretrain_losses_ = []
        self.model.train()
        predictor.train()
        for ep in range(self.pretrain_epochs):
            pre_opt.zero_grad()
            s_ctx = self.model(X_tensor[:, :ctx_len])
            with torch.no_grad():
                s_tgt = self.ema_model(X_tensor[:, ctx_len:])
            pred = predictor(s_ctx)
            loss = nn.functional.mse_loss(pred, s_tgt)
            loss.backward()
            pre_opt.step()
            self._ema_update()
            self.pretrain_losses_.append(float(loss.detach()))
            if tracker is not None:
                tracker.log({"pretrain_loss": float(loss.detach())}, step=ep + 1)

        # 用 EMA 权重初始化下游 encoder（EMA 版表征更平滑）
        self.model.load_state_dict(self.ema_model.state_dict())

        # ============ Phase 2: 下游 forecast 微调 ============
        head = nn.Linear(self.d_model, self.forecast_horizon).to(self.device)
        opt = torch.optim.AdamW(list(self.model.parameters()) +
                                list(head.parameters()), lr=self.lr)
        self.model.train()
        head.train()
        for ep in range(self.epochs):
            opt.zero_grad()
            s_all = self.model(X_tensor)
            out = head(s_all)
            loss = nn.functional.mse_loss(out, y_tensor)
            loss.backward()
            opt.step()
            if tracker is not None:
                tracker.log({"loss": float(loss.detach())},
                            step=self.pretrain_epochs + ep + 1)

        # 组装推理模型: encoder + head（state_dict 兼容 TorchForecastMixin）
        self.model.eval()
        self.head = head.eval()

        # 供 _predict_first_step 使用的整体推理模块
        class _Inference(nn.Module):
            def __init__(self, encoder, head):
                super().__init__()
                self.encoder = encoder
                self.head = head

            def forward(self, x):
                return self.head(self.encoder(x.squeeze(-1)))

        self.inference_model = _Inference(self.model, self.head)
        self._after_fit_(target_norm)
        return self

    # ---- 推理 ----

    def _forward_last_window(self, seq_norm):
        """(L,) 归一化序列 -> (forecast_horizon,) 归一化预测。"""
        self.inference_model.eval()
        with torch.no_grad():
            x = torch.FloatTensor(np.asarray(seq_norm, dtype=np.float32))
            x = x[-self.time_period:].unsqueeze(0).to(self.device)
            return self.inference_model(x).cpu().numpy()[0]

    def udf_transform(self, s: pd.DataFrame, **kwargs) -> pd.DataFrame:
        target = s[self.input_cols[0]].values.astype(np.float32)
        target_norm = (target - self.data_mean) / self.data_std
        if len(target_norm) >= self.time_period:
            pred = self._forward_last_window(target_norm)
        else:
            pred = np.zeros(self.forecast_horizon)
        pred = np.asarray(pred, dtype=float) * self.data_std + self.data_mean
        return pd.DataFrame({self.output_col: pred})

    def _window_tensor(self, seq):
        """单条流式 hook（fc 头无 n_patches 约束，但需截取窗口）。"""
        seq = np.asarray(seq, dtype=np.float32)[-self.time_period:]
        return torch.FloatTensor(seq).unsqueeze(0).to(self.device)

    def _predict_first_step(self, window):
        pred = self._forward_last_window(window)
        return float(pred[0]) * self.data_std + self.data_mean

    # ---- 序列化（encoder + head 双模块）----

    def udf_get_params(self) -> dict:
        import io
        buf = io.BytesIO()
        torch.save({"encoder": self.model.state_dict(),
                    "head": self.head.state_dict()}, buf)
        return {"state_bytes": buf.getvalue(),
                "pretrain_losses": self.pretrain_losses_,
                "input_cols": self.input_cols,
                "data_mean": self.data_mean, "data_std": self.data_std,
                "time_period": self.time_period,
                "patch_len": self.patch_len, "stride": self.stride,
                "d_model": self.d_model, "nhead": self.nhead,
                "num_layers": self.num_layers,
                "pretrain_epochs": self.pretrain_epochs, "epochs": self.epochs,
                "ema_momentum": self.ema_momentum,
                "lr": self.lr, "pretrain_lr": self.pretrain_lr,
                "dropout": self.dropout}

    def udf_set_params(self, params: dict):
        import io
        # 先恢复标量属性(重建 encoder 需要正确维度), 再加载权重
        self.pretrain_losses_ = params["pretrain_losses"]
        self.input_cols = params["input_cols"]
        self.data_mean = params["data_mean"]
        self.data_std = params["data_std"]
        self.time_period = params["time_period"]
        self.d_model = params["d_model"]
        self.nhead = params["nhead"]
        self.num_layers = params["num_layers"]
        self.pretrain_epochs = params["pretrain_epochs"]
        self.epochs = params["epochs"]
        self.ema_momentum = params["ema_momentum"]
        self.lr = params["lr"]
        self.pretrain_lr = params["pretrain_lr"]
        self.dropout = params["dropout"]
        buf = io.BytesIO(params["state_bytes"])
        state = torch.load(buf, map_location="cpu")
        self.model = self._build_encoder().to(self.device)
        self.model.load_state_dict(state["encoder"])
        head = nn.Linear(self.d_model, self.forecast_horizon).to(self.device)
        head.load_state_dict(state["head"])
        self.head = head

        class _Inference(nn.Module):
            def __init__(self, encoder, head):
                super().__init__()
                self.encoder = encoder
                self.head = head

            def forward(self, x):
                return self.head(self.encoder(x.squeeze(-1)))

        self.inference_model = _Inference(self.model, self.head).eval()


class TSJEPAClassification(PipeBase):
    """时序 JEPA 分类：自监督预训练表征 + 线性分类头（v0.2.21 新增）。

    场景：窗口级状态分类 / 异常检测——用大量无标注序列做 JEPA 表征
    预训练，再用少量窗口标签微调分类头（可配合 pretrain() 两步 API）。

    标签约定：y 与序列行对齐，每个窗口取【窗末行】的标签。

    Example:
        >>> from easymlops.ts.jepa import TSJEPAClassification
        >>> pipe = TSJEPAClassification(time_period=64, pretrain_epochs=10)
        >>> pipe.fit(ts_df, y=y_series)          # y 与 ts_df 行对齐
        >>> pipe.transform(ts_df)                # {'label', 'confidence'}
    """

    def __init__(self, output_col="label", input_cols=None,
                 time_period=64, patch_len=16, stride=16,
                 d_model=32, nhead=4, num_layers=2,
                 pretrain_epochs=10, epochs=30,
                 ema_momentum=0.99, lr=1e-3, pretrain_lr=1e-3,
                 dropout=0.1, class_weight=None, random_state=42, **kwargs):
        super().__init__(**kwargs)
        self.output_col = output_col
        self.input_cols = input_cols
        self.time_period = time_period
        self.patch_len = patch_len
        self.stride = stride
        self.d_model = d_model
        self.nhead = nhead
        self.num_layers = num_layers
        self.pretrain_epochs = pretrain_epochs
        self.epochs = epochs
        self.ema_momentum = float(ema_momentum)
        self.lr = lr
        self.pretrain_lr = pretrain_lr
        self.dropout = dropout
        self.class_weight = class_weight
        self.random_state = int(random_state)
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.model = None
        self.ema_model = None
        self.head = None
        self.label2id = {}
        self.id2label = {}
        self.pretrain_losses_ = []
        self._jepa_pretrained_state = None
        self._jepa_pretrain_losses_ = []

    def _build_encoder(self):
        """与 TSJEPA 同构的 encoder（模块级共享逻辑，勿用 mixin——
        框架 get_params 按 __base__ 链遍历，mixin 会破坏存档字段收集）。"""
        class _Encoder(nn.Module):
            def __init__(self, patch_len, d_model, nhead, num_layers, dropout):
                super().__init__()
                self.patch_len = patch_len
                self.proj = nn.Linear(patch_len, d_model)
                self.pos = nn.Parameter(torch.zeros(1, 512, d_model))
                layer = nn.TransformerEncoderLayer(
                    d_model, nhead, dim_feedforward=d_model * 4,
                    dropout=dropout, batch_first=True)
                self.blocks = nn.TransformerEncoder(layer, num_layers)
                self.norm = nn.LayerNorm(d_model)

            def forward(self, x):
                patches = x.unfold(1, self.patch_len, self.patch_len)
                h = self.proj(patches)
                h = h + self.pos[:, :h.size(1), :]
                h = self.blocks(h)
                return self.norm(h.mean(dim=1))

        return _Encoder(self.patch_len, self.d_model, self.nhead,
                        self.num_layers, self.dropout)

    def _ema_update(self):
        with torch.no_grad():
            d = self.ema_model.state_dict()
            for k, v in self.model.state_dict().items():
                d[k].mul_(self.ema_momentum).add_(v, alpha=1 - self.ema_momentum)
            self.ema_model.load_state_dict(d)

    def _jepa_pretrain(self, X_tensor):
        """表征空间遮蔽预测预训练（context 75% → 尾部 25% 表征）。"""
        self.model = self._build_encoder().to(self.device)
        self.ema_model = self._build_encoder().to(self.device)
        self.ema_model.load_state_dict(self.model.state_dict())
        for p in self.ema_model.parameters():
            p.requires_grad_(False)
        predictor = nn.Sequential(
            nn.Linear(self.d_model, self.d_model), nn.GELU(),
            nn.Linear(self.d_model, self.d_model)).to(self.device)
        L = X_tensor.shape[1]
        pl = self.patch_len
        if L < 2 * pl:
            # 窗口不足以切出两段完整 patch → 跳过预训练（表征随机初始化）
            self.pretrain_losses_ = []
            self.model.load_state_dict(self.ema_model.state_dict())
            return
        ctx_len = min(max(pl, int(L * 0.75)), L - pl)   # 保证 target 段 >= patch_len
        pre_opt = torch.optim.AdamW(
            list(self.model.parameters()) + list(predictor.parameters()),
            lr=self.pretrain_lr)
        self.pretrain_losses_ = []
        self.model.train()
        predictor.train()
        for ep in range(self.pretrain_epochs):
            pre_opt.zero_grad()
            s_ctx = self.model(X_tensor[:, :ctx_len])
            with torch.no_grad():
                s_tgt = self.ema_model(X_tensor[:, ctx_len:])
            loss = nn.functional.mse_loss(predictor(s_ctx), s_tgt)
            loss.backward()
            pre_opt.step()
            self._ema_update()
            self.pretrain_losses_.append(float(loss.detach()))
        self.model.load_state_dict(self.ema_model.state_dict())

    def _window_label(self, y_series):
        """滑窗 + 窗末标签: X (N, L), win_y (N,)。标签可为字符串。"""
        v = np.asarray(y_series)
        X = [v[i:i + self.time_period]
             for i in range(len(v) - self.time_period + 1)]
        win_y = [v[i + self.time_period - 1]
                 for i in range(len(v) - self.time_period + 1)]
        return np.array(X), np.array(win_y)

    def pretrain(self, ts_df: pd.DataFrame):
        """半监督两步 API：无标注时序上跑 JEPA 自监督预训练（无需 y）。"""
        if self.input_cols is None or len(self.input_cols) == 0:
            numeric_cols = ts_df.select_dtypes(include=[np.number]).columns.tolist()
            self.input_cols = numeric_cols[:1] if numeric_cols \
                else [ts_df.columns[0]]
        target = ts_df[self.input_cols[0]].values.astype(np.float32)
        self.data_mean = np.mean(target)
        self.data_std = np.std(target) + 1e-8
        target_norm = (target - self.data_mean) / self.data_std
        self.time_period = min(self.time_period, len(target_norm))
        X, _ = self._window_label(target_norm)
        torch.manual_seed(self.random_state)
        self.device = torch.device("cuda" if torch.cuda.is_available()
                                   else "cpu")
        self._jepa_pretrain(torch.FloatTensor(X).to(self.device))
        self._jepa_pretrained_state = {k: v.cpu().clone()
                                       for k, v in
                                       self.model.state_dict().items()}
        self._jepa_pretrain_losses_ = list(self.pretrain_losses_)
        return self

    def fit(self, s: pd.DataFrame, y=None, **kwargs):
        """y 与序列行对齐；每个训练窗口取窗末行的标签。"""
        if self.input_cols is None or len(self.input_cols) == 0:
            numeric = s.select_dtypes(include=[np.number]).columns.tolist()
            self.input_cols = numeric[:1] if numeric else [s.columns[0]]
        target = s[self.input_cols[0]].values.astype(np.float32)
        self.data_mean = np.mean(target)
        self.data_std = np.std(target) + 1e-8
        target_norm = (target - self.data_mean) / self.data_std
        self.time_period = min(self.time_period, len(target_norm))

        # 标签映射（y 为原始标签序列，与行对齐）
        y_series = pd.Series(y).reset_index(drop=True)
        labels = sorted(y_series.dropna().unique().tolist(),
                        key=lambda v: str(v))
        self.id2label = {i: l for i, l in enumerate(labels)}
        self.label2id = {l: i for i, l in self.id2label.items()}

        X, win_y = self._window_label(target_norm)
        # 窗末标签取自【原始标签序列】窗末行
        _, win_raw_y = self._window_label(y_series.values)
        X_tensor = torch.FloatTensor(X).to(self.device)
        y_ids = torch.LongTensor([self.label2id[v] for v in win_raw_y
                                  if v in self.label2id]).to(self.device)
        # 对齐: 窗末原始标签若为 NaN 则剔除该窗
        valid = np.array([v in self.label2id for v in win_raw_y])
        X_tensor = X_tensor[torch.from_numpy(valid).to(self.device)]

        torch.manual_seed(self.random_state)
        # Phase 1: JEPA 自监督预训练（pretrain() 已跑过则迁移其权重）
        if getattr(self, "_jepa_pretrained_state", None) is not None:
            self._jepa_pretrain(X_tensor)
            self.model.load_state_dict({k: v.to(self.device)
                                        for k, v in
                                        self._jepa_pretrained_state.items()})
            self.pretrain_losses_ = self._jepa_pretrain_losses_
        else:
            self._jepa_pretrain(X_tensor)

        # Phase 2: 分类头微调（冻结 encoder，线性探测）
        self.head = nn.Linear(self.d_model, len(labels)).to(self.device)
        weight_t = None
        if self.class_weight:
            weight_t = torch.FloatTensor(
                [self.class_weight.get(self.id2label[i], 1.0)
                 for i in range(len(labels))]).to(self.device)
        opt = torch.optim.AdamW(self.head.parameters(), lr=self.lr)
        criterion = nn.CrossEntropyLoss(weight=weight_t)
        self.model.eval()
        self.head.train()
        for ep in range(self.epochs):
            opt.zero_grad()
            with torch.no_grad():
                s_all = self.model(X_tensor)
            out = self.head(s_all)
            loss = criterion(out, y_ids)
            loss.backward()
            opt.step()

        self.model.eval()
        self.head.eval()
        # 框架字段: forecast 版经 _after_fit_ 设置, 分类版显式补
        self.input_col_names = list(self.input_cols)
        self.output_col_names = [self.output_col, "confidence"]
        return self

    def _predict_last_window(self, target_norm):
        """末窗 → (label, confidence)。"""
        x = torch.FloatTensor(np.asarray(target_norm[-self.time_period:],
                                         dtype=np.float32))
        x = x.unsqueeze(0).to(self.device)
        self.model.eval()
        self.head.eval()
        with torch.no_grad():
            probs = torch.softmax(self.head(self.model(x)), -1)[0].cpu().numpy()
        idx = int(np.argmax(probs))
        return self.id2label[idx], float(probs[idx])

    def udf_transform(self, s: pd.DataFrame, **kwargs) -> pd.DataFrame:
        target = s[self.input_cols[0]].values.astype(np.float32)
        target_norm = (target - self.data_mean) / self.data_std
        if len(target_norm) >= self.time_period:
            label, conf = self._predict_last_window(target_norm)
        else:
            label, conf = None, None
        return pd.DataFrame({self.output_col: [label],
                             "confidence": [conf]})

    def udf_transform_single(self, s, **kwargs):
        target = float(s[self.input_cols[0]]) \
            if not isinstance(s, dict) else float(s.get(self.input_cols[0], 0))
        # 单条语义: 累积窗口由调用方维护; 此处按可用的历史推断
        raise Exception("use transform with the full window DataFrame")

    def udf_get_params(self) -> dict:
        import io
        buf = io.BytesIO()
        torch.save({"encoder": self.model.state_dict(),
                    "head": self.head.state_dict()}, buf)
        return {"state_bytes": buf.getvalue(),
                "label2id": self.label2id, "id2label": self.id2label,
                "input_cols": self.input_cols,
                "data_mean": self.data_mean, "data_std": self.data_std,
                "time_period": self.time_period,
                "pretrain_losses": self.pretrain_losses_,
                "patch_len": self.patch_len, "stride": self.stride,
                "d_model": self.d_model, "nhead": self.nhead,
                "num_layers": self.num_layers,
                "pretrain_epochs": self.pretrain_epochs, "epochs": self.epochs,
                "ema_momentum": self.ema_momentum, "lr": self.lr,
                "pretrain_lr": self.pretrain_lr, "dropout": self.dropout,
                "class_weight": self.class_weight,
                "random_state": self.random_state,
                "output_col": self.output_col}

    def udf_set_params(self, params: dict):
        import io
        # 先恢复标量属性（重建 encoder 需要正确维度）
        self.label2id = params["label2id"]
        self.id2label = {int(k): v for k, v in params["id2label"].items()}
        self.input_cols = params["input_cols"]
        self.data_mean = params["data_mean"]
        self.data_std = params["data_std"]
        self.time_period = params["time_period"]
        self.pretrain_losses_ = params["pretrain_losses"]
        self.patch_len = params["patch_len"]
        self.stride = params["stride"]
        self.d_model = params["d_model"]
        self.nhead = params["nhead"]
        self.num_layers = params["num_layers"]
        self.pretrain_epochs = params["pretrain_epochs"]
        self.epochs = params["epochs"]
        self.ema_momentum = params["ema_momentum"]
        self.lr = params["lr"]
        self.pretrain_lr = params["pretrain_lr"]
        self.dropout = params["dropout"]
        self.class_weight = params["class_weight"]
        self.random_state = params["random_state"]
        self.output_col = params["output_col"]
        buf = io.BytesIO(params["state_bytes"])
        state = torch.load(buf, map_location="cpu")
        self.model = self._build_encoder().to(self.device)
        self.model.load_state_dict(state["encoder"])
        self.head = nn.Linear(self.d_model, len(self.label2id)).to(self.device)
        self.head.load_state_dict(state["head"])
        self.model.eval()
        self.head.eval()
