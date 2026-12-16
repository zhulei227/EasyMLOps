# -*- coding: utf-8 -*-
"""
TabularJEPA：表格 JEPA 自监督预训练 + 下游监督微调（v0.2.21 新增）。

JEPA（Joint-Embedding Predictive Architecture）的表格版：
  - Phase 1 自监督预训练：随机遮蔽部分列（数值列置 0=均值、类别列置
    未知 token index=0），context encoder 编码遮蔽行，predictor 在
    【表征空间】预测 EMA target encoder 对完整行的表征（不重建原值）
  - Phase 2 下游微调：预训练权重（embeddings + trunk）初始化正式模型，
    默认冻结 trunk 只训 final 层（线性探测范式，防小标注带偏）
  - 继承 TabularMLPClassification/Regression：自动获得概率输出列契约 /
    save / load / export_onnx

价值场景: 少量标注 + 大量无标注行的表格小样本半监督。
依赖: torch（零新依赖）。

Example:
    >>> from easymlops.table.jepa import TabularJEPAClassification
    >>> pipe = TabularJEPAClassification(y=y, pretrain_epochs=10, epochs=20)
    >>> pipe.fit(df)
    >>> out = pipe.transform(df)
"""

import numpy as np
import pandas as pd
import torch
import torch.nn as nn

from easymlops.table.nn import TabularMLPClassification, \
    TabularMLPRegression


def _jepa_pretrain(self, s):
    """Phase 1: 表征空间遮蔽预测。返回 (预训练版模型, losses)。"""
    self.device = "cuda" if torch.cuda.is_available() else "cpu"
    num_x = torch.FloatTensor(self._num_array(s)).to(self.device)
    cat_x = torch.LongTensor(self._cat_array(s)).to(self.device)

    # 预训练 encoder: 与下游 TabularMLP 同结构, final 输出 d_model
    d_model = self.jepa_hidden_dims[-1] if self.jepa_hidden_dims else 32
    pre_model = self._build_model(out_dim=d_model).to(self.device)
    ema_model = self._build_model(out_dim=d_model).to(self.device)
    ema_model.load_state_dict(pre_model.state_dict())
    for p in ema_model.parameters():
        p.requires_grad_(False)
    predictor = nn.Sequential(
        nn.Linear(d_model, d_model), nn.GELU(),
        nn.Linear(d_model, d_model)).to(self.device)

    n_num = num_x.shape[1]
    n_cat = cat_x.shape[1]
    if n_num + n_cat == 0:
        raise Exception("TabularJEPA requires at least one feature column")

    opt = torch.optim.AdamW(list(pre_model.parameters()) +
                            list(predictor.parameters()),
                            lr=self.jepa_pretrain_lr)
    losses = []
    n_rows = num_x.shape[0]
    batch = self.jepa_batch
    pre_model.train()
    predictor.train()
    for ep in range(self.jepa_pretrain_epochs):
        perm = torch.randperm(n_rows, device=self.device)
        ep_loss, n_batch = 0.0, 0
        for i in range(0, n_rows, batch):
            idx = perm[i:i + batch]
            b_num = num_x[idx].clone()
            b_cat = cat_x[idx].clone()
            if n_num:
                mask_num = (torch.rand(idx.shape[0], n_num,
                                       device=self.device) < 0.3).float()
                b_num = b_num * (1 - mask_num)   # 置 0(标准化后=均值)
            if n_cat:
                mask_cat = (torch.rand(idx.shape[0], n_cat,
                                       device=self.device) < 0.3)
                b_cat = b_cat.masked_fill(mask_cat, 0)   # 未知 token
            opt.zero_grad()
            s_ctx = pre_model(b_num, b_cat)
            with torch.no_grad():
                s_tgt = ema_model(num_x[idx], cat_x[idx])
            loss = nn.functional.mse_loss(predictor(s_ctx), s_tgt)
            loss.backward()
            opt.step()
            with torch.no_grad():
                d = ema_model.state_dict()
                for k, v in pre_model.state_dict().items():
                    d[k].mul_(self.jepa_ema).add_(v, alpha=1 - self.jepa_ema)
                ema_model.load_state_dict(d)
            ep_loss += float(loss.detach())
            n_batch += 1
        losses.append(ep_loss / max(1, n_batch))

    # EMA 权重回填预训练 encoder
    pre_model.load_state_dict(ema_model.state_dict())
    return pre_model, losses


def _jepa_transfer(self, pre_model, target_model, freeze_backbone=True):
    """预训练 embeddings+trunk 权重 → 正式模型。

    freeze_backbone=True（默认，标准 JEPA 线性探测范式）：冻结
    embeddings+trunk 只训 final 层——小标注量下防止 trunk 被带偏。"""
    pre_state = pre_model.state_dict()
    tgt_state = target_model.state_dict()
    with torch.no_grad():
        for k, v in pre_state.items():
            if k in tgt_state and tgt_state[k].shape == v.shape:
                tgt_state[k].copy_(v)
    target_model.load_state_dict(tgt_state)
    if freeze_backbone:
        # trunk = 除最后一个 Linear(即 mlp 尾层)外的全部参数
        final_keys = {k for k in tgt_state
                      if k.startswith("mlp.") and k.split(".")[1].isdigit()
                      and int(k.split(".")[1]) == len(target_model.mlp) - 1}
        for k, p in target_model.named_parameters():
            p.requires_grad_(k not in final_keys)
    return target_model


class TabularJEPAClassification(TabularMLPClassification):
    """表格 JEPA 自监督预训练 → 分类微调（输出契约同 TabularMLPClassification）。

    注意: 直接继承下游类（不引入中间 mixin）——框架 get_params 按
    __base__ 链遍历收集存档字段，插入非 TablePipeObjectBase 子类的
    mixin 会使遍历提前终止，存档缺框架字段（input_col_names 等）
    导致 load 后 transform 崩溃。
    """

    _jepa_pretrain = _jepa_pretrain
    _jepa_transfer = _jepa_transfer

    def __init__(self, y=None, cols="all", categorical_cols=None,
                 numeric_cols=None, embedding_dim=4, hidden_dims=(32,),
                 dropout=0.1, epochs=30, batch_size=32, lr=1e-3,
                 random_state=42,
                 pretrain_epochs=10, pretrain_lr=1e-3, jepa_ema=0.99,
                 jepa_batch=64, **kwargs):
        self.jepa_pretrain_epochs = pretrain_epochs
        self.jepa_pretrain_lr = pretrain_lr
        self.jepa_ema = float(jepa_ema)
        self.jepa_batch = batch_size
        self.jepa_hidden_dims = tuple(hidden_dims)
        super().__init__(y=y, cols=cols, categorical_cols=categorical_cols,
                         numeric_cols=numeric_cols, embedding_dim=embedding_dim,
                         hidden_dims=hidden_dims, dropout=dropout,
                         epochs=epochs, batch_size=batch_size, lr=lr,
                         random_state=random_state, **kwargs)
        self.pretrain_losses_ = []
        self._jepa_pretrained_state = None
        self._jepa_pretrain_losses_ = []


    def pretrain(self, s: pd.DataFrame):
        """半监督两步 API 第一步：无标注数据上跑 JEPA 自监督预训练。

        只需列结构一致（同 cols），不需要 y。之后调用 fit(labeled_df)
        时自动迁移预训练权重（跳过 fit 内部的预训练阶段）。
        可先在大规模无标注行上预训练，再用少量标注行微调。

        Returns:
            self
        """
        self._learn_prep(s)
        pre_model, losses = self._jepa_pretrain(s)
        self._jepa_pretrained_state = {
            k: v.cpu().clone() for k, v in pre_model.state_dict().items()}
        self._jepa_pretrain_losses_ = losses
        return self

    def udf_fit(self, s, **kwargs):
        from easymlops.core.tracker import pop_tracker
        tracker = pop_tracker(kwargs)
        self._learn_prep(s)
        targets = self.y.map(self.label2id).to_numpy(dtype=np.int64)
        out_dim = self.num_class

        if self._jepa_pretrained_state is not None:
            # 半监督两步 API: pretrain() 已跑过自监督, 直接迁移
            pre_model = self._build_model(out_dim=self.jepa_hidden_dims[-1])
            pre_model.load_state_dict(self._jepa_pretrained_state)
            self.pretrain_losses_ = self._jepa_pretrain_losses_
        else:
            pre_model, self.pretrain_losses_ = self._jepa_pretrain(s)
        target_model = self._build_model(out_dim=out_dim)
        self._jepa_transfer(pre_model, target_model)
        self._train(self._num_array(s), self._cat_array(s), targets, out_dim,
                    tracker=tracker, pretrained_model=target_model)
        return self


class TabularJEPARegression(TabularMLPRegression):
    """表格 JEPA 自监督预训练 → 回归微调（输出契约同 TabularMLPRegression）。"""

    _jepa_pretrain = _jepa_pretrain
    _jepa_transfer = _jepa_transfer

    def __init__(self, y=None, cols="all", categorical_cols=None,
                 numeric_cols=None, embedding_dim=4, hidden_dims=(32,),
                 dropout=0.1, epochs=30, batch_size=32, lr=1e-3,
                 random_state=42,
                 pretrain_epochs=10, pretrain_lr=1e-3, jepa_ema=0.99,
                 jepa_batch=64, **kwargs):
        self.jepa_pretrain_epochs = pretrain_epochs
        self.jepa_pretrain_lr = pretrain_lr
        self.jepa_ema = float(jepa_ema)
        self.jepa_batch = batch_size
        self.jepa_hidden_dims = tuple(hidden_dims)
        super().__init__(y=y, cols=cols, categorical_cols=categorical_cols,
                         numeric_cols=numeric_cols, embedding_dim=embedding_dim,
                         hidden_dims=hidden_dims, dropout=dropout,
                         epochs=epochs, batch_size=batch_size, lr=lr,
                         random_state=random_state, **kwargs)
        self.pretrain_losses_ = []
        self._jepa_pretrained_state = None
        self._jepa_pretrain_losses_ = []


    def pretrain(self, s: pd.DataFrame):
        """半监督两步 API 第一步：无标注数据上跑 JEPA 自监督预训练。

        只需列结构一致（同 cols），不需要 y。之后调用 fit(labeled_df)
        时自动迁移预训练权重（跳过 fit 内部的预训练阶段）。
        可先在大规模无标注行上预训练，再用少量标注行微调。

        Returns:
            self
        """
        self._learn_prep(s)
        pre_model, losses = self._jepa_pretrain(s)
        self._jepa_pretrained_state = {
            k: v.cpu().clone() for k, v in pre_model.state_dict().items()}
        self._jepa_pretrain_losses_ = losses
        return self

    def udf_fit(self, s, **kwargs):
        from easymlops.core.tracker import pop_tracker
        tracker = pop_tracker(kwargs)
        self._learn_prep(s)
        targets = np.asarray(self.y, dtype=np.float32)
        out_dim = 1

        if self._jepa_pretrained_state is not None:
            pre_model = self._build_model(out_dim=self.jepa_hidden_dims[-1])
            pre_model.load_state_dict(self._jepa_pretrained_state)
            self.pretrain_losses_ = self._jepa_pretrain_losses_
        else:
            pre_model, self.pretrain_losses_ = self._jepa_pretrain(s)
        target_model = self._build_model(out_dim=out_dim)
        self._jepa_transfer(pre_model, target_model)
        self._train(self._num_array(s), self._cat_array(s), targets, out_dim,
                    tracker=tracker, pretrained_model=target_model)
        return self
