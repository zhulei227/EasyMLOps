# -*- coding: utf-8 -*-
"""
TextJEPA：文本 JEPA 自监督预训练 + 句子分类（v0.2.21 新增）。

JEPA（Joint-Embedding Predictive Architecture）的文本版（句级表征预测，
非 token 级 MLM）：
  - Phase 1 自监督预训练：随机遮蔽 ~15% token（[MASK]），context encoder
    编码遮蔽句的 [CLS] 表征，predictor 在【表征空间】预测 EMA target
    encoder 对完整句的表征（不重建 token）
  - Phase 2 下游微调：迁移 encoder 权重（默认冻结 trunk 线性探测）
    + 分类头
  - 基于 transformers encoder（默认 prajjwal1/bert-tiny，4.4M，CPU 可训）

Example:
    >>> from easymlops.llm.text_jepa import TextJEPAClassification
    >>> pipe = TextJEPAClassification(pretrain_texts=corpus, epochs=10)
    >>> pipe.fit(labeled_df, text_col="text", y=y)
    >>> out = pipe.transform(test_df, text_col="text")
"""

import numpy as np
import pandas as pd
import torch
import torch.nn as nn

from easymlops.table.core.pipe import TablePipeObjectBase


class TextJEPAClassification(TablePipeObjectBase):
    """文本 JEPA 自监督预训练 → 句子分类。

    Args:
        model_id: transformers encoder（默认 bert-tiny，CPU 可训）
        mask_ratio: 预训练 token 遮蔽比例
        pretrain_epochs: 自监督预训练轮数
        epochs: 下游分类微调轮数（head-only 需较大 lr/轮次）
        lr / pretrain_lr: 学习率
        freeze_backbone: 是否冻结迁移的 encoder（默认 True 线性探测）
        max_length: tokenizer 截断长度
        text_col: transform 时文本列名
    """

    def __init__(self, model_id="prajjwal1/bert-tiny", mask_ratio=0.15,
                 jepa_ema=0.99,
                 pretrain_epochs=5, epochs=20, lr=1e-2, pretrain_lr=2e-5,
                 freeze_backbone=True, max_length=64, batch_size=16,
                 text_col=None, random_state=42, **kwargs):
        super().__init__(**kwargs)
        self.model_id = model_id
        self.mask_ratio = float(mask_ratio)
        self.jepa_ema = float(jepa_ema)
        self.pretrain_epochs = int(pretrain_epochs)
        self.epochs = int(epochs)
        self.lr = float(lr)
        self.pretrain_lr = float(pretrain_lr)
        self.freeze_backbone = bool(freeze_backbone)
        self.max_length = int(max_length)
        self.batch_size = int(batch_size)
        self.text_col = text_col
        self.random_state = int(random_state)
        self.device = torch.device("cuda" if torch.cuda.is_available()
                                   else "cpu")
        self.encoder = None
        self.head = None
        self.tokenizer = None
        self.label2id = {}
        self.id2label = {}
        self.pretrain_losses_ = []

    # ---- 基建 ----

    def _load_tokenizer_encoder(self, out_dim=None):
        """加载 tokenizer 与 encoder（缓存复用）。"""
        if self.tokenizer is None:
            from transformers import AutoTokenizer, AutoModel
            self.tokenizer = AutoTokenizer.from_pretrained(self.model_id)
            base = AutoModel.from_pretrained(self.model_id)
            hidden = base.config.hidden_size
            if out_dim is not None:
                # 预训练版: final 投影到 out_dim(表征空间)
                self.encoder = _TextEncoder(base, hidden, out_dim)
            else:
                self.encoder = _TextEncoder(base, hidden, hidden)
        return self.encoder

    def _encode(self, texts):
        return self.tokenizer(list(texts), padding=True, truncation=True,
                              max_length=self.max_length,
                              return_tensors="pt")

    # ---- Phase 1: 自监督预训练 ----

    def pretrain(self, texts):
        """无标注语料上跑 JEPA 预训练（token 遮蔽 → 表征空间预测）。

        Returns:
            self
        """
        torch.manual_seed(self.random_state)
        self.device = torch.device("cuda" if torch.cuda.is_available()
                                   else "cpu")
        encoder = self._load_tokenizer_encoder().to(self.device)
        ema = _TextEncoder.__new__(_TextEncoder)
        # EMA 结构复制（含投影层）
        ema = self._copy_encoder(encoder)
        for p in ema.parameters():
            p.requires_grad_(False)
        predictor = nn.Sequential(
            nn.Linear(encoder.out_dim, encoder.out_dim), nn.GELU(),
            nn.Linear(encoder.out_dim, encoder.out_dim)).to(self.device)

        enc = self._encode(texts)
        input_ids = enc["input_ids"].to(self.device)
        attention_mask = enc["attention_mask"].to(self.device)
        n = input_ids.shape[0]

        opt = torch.optim.AdamW(list(encoder.parameters()) +
                                list(predictor.parameters()),
                                lr=self.pretrain_lr)
        self.pretrain_losses_ = []
        encoder.train()
        predictor.train()
        for ep in range(self.pretrain_epochs):
            perm = torch.randperm(n, device=self.device)
            ep_loss, n_b = 0.0, 0
            for i in range(0, n, self.batch_size):
                idx = perm[i:i + self.batch_size]
                b_ids = input_ids[idx].clone()
                b_mask = attention_mask[idx]
                # token 遮蔽: 15% 置 [MASK]（只遮非特殊 token）
                mask_token_id = self.tokenizer.mask_token_id
                special = torch.zeros_like(b_ids, dtype=torch.bool)
                for sid in (self.tokenizer.cls_token_id,
                            self.tokenizer.sep_token_id,
                            self.tokenizer.pad_token_id):
                    if sid is not None:
                        special |= b_ids == sid
                token_mask = ((torch.rand(b_ids.shape, device=self.device)
                               < self.mask_ratio) & ~special)
                b_ids[token_mask] = mask_token_id
                opt.zero_grad()
                s_ctx = encoder(b_ids, b_mask)
                with torch.no_grad():
                    s_tgt = ema(input_ids[idx], b_mask)
                loss = nn.functional.mse_loss(predictor(s_ctx), s_tgt)
                loss.backward()
                opt.step()
                with torch.no_grad():
                    d = ema.state_dict()
                    for k, v in encoder.state_dict().items():
                        d[k].mul_(self.jepa_ema).add_(v,
                                                      alpha=1 - self.jepa_ema)
                    ema.load_state_dict(d)
                ep_loss += float(loss.detach())
                n_b += 1
            self.pretrain_losses_.append(ep_loss / max(1, n_b))

        # EMA 权重回填
        encoder.load_state_dict(ema.state_dict())
        # 缓存预训练权重供 fit 迁移
        self._pretrained_state = {k: v.cpu().clone()
                                  for k, v in encoder.state_dict().items()}
        return self

    def _copy_encoder(self, encoder):
        import copy
        return copy.deepcopy(encoder).to(self.device)

    # ---- Phase 2 + 推理 ----

    def fit(self, s: pd.DataFrame, text_col=None, y=None, **kwargs):
        """有标注数据微调（若调过 pretrain() 则迁移预训练权重）。"""
        torch.manual_seed(self.random_state)
        self.device = torch.device("cuda" if torch.cuda.is_available()
                                   else "cpu")
        if text_col is not None:
            self.text_col = text_col
        if self.text_col is None:
            raise Exception("text_col is required (fit or __init__)")

        y_series = pd.Series(y).reset_index(drop=True)
        labels = sorted(y_series.dropna().unique().tolist(),
                        key=lambda v: str(v))
        self.id2label = {i: l for i, l in enumerate(labels)}
        self.label2id = {l: i for i, l in self.id2label.items()}

        encoder = self._load_tokenizer_encoder().to(self.device)
        if getattr(self, "_pretrained_state", None) is not None:
            encoder.load_state_dict(self._pretrained_state)
        encoder.to(self.device)
        if self.freeze_backbone:
            for p in encoder.parameters():
                p.requires_grad_(False)
        hidden = encoder.out_dim
        self.head = nn.Linear(hidden, len(labels)).to(self.device)

        enc = self._encode(s[self.text_col].tolist())
        input_ids = enc["input_ids"].to(self.device)
        attention_mask = enc["attention_mask"].to(self.device)
        y_ids = torch.LongTensor([self.label2id[v]
                                  for v in y_series.tolist()]).to(self.device)

        trainable = [p for p in encoder.parameters() if p.requires_grad] + \
            list(self.head.parameters())
        opt = torch.optim.AdamW(trainable, lr=self.lr)
        criterion = nn.CrossEntropyLoss()
        encoder.train()
        self.head.train()
        n = input_ids.shape[0]
        for ep in range(self.epochs):
            perm = torch.randperm(n, device=self.device)
            for i in range(0, n, self.batch_size):
                idx = perm[i:i + self.batch_size]
                opt.zero_grad()
                feats = encoder(input_ids[idx], attention_mask[idx])
                loss = criterion(self.head(feats), y_ids[idx])
                loss.backward()
                opt.step()
        encoder.eval()
        self.head.eval()
        return self

    def transform(self, s: pd.DataFrame, text_col=None, **kwargs):
        if text_col is not None:
            self.text_col = text_col
        self.encoder.eval()
        self.head.eval()
        enc = self._encode(s[self.text_col].tolist())
        with torch.no_grad():
            feats = self.encoder(enc["input_ids"].to(self.device),
                                 enc["attention_mask"].to(self.device))
            probs = torch.softmax(self.head(feats), -1).cpu().numpy()
        labels = [self.id2label[int(i)] for i in np.argmax(probs, axis=1)]
        return pd.DataFrame({"label": labels,
                             "confidence": np.max(probs, axis=1)})

    def udf_get_params(self) -> dict:
        import io
        buf = io.BytesIO()
        torch.save({"encoder": self.encoder.state_dict(),
                    "head": self.head.state_dict()}, buf)
        return {"state_bytes": buf.getvalue(),
                "label2id": self.label2id,
                "id2label": {str(k): v for k, v in self.id2label.items()},
                "model_id": self.model_id, "text_col": self.text_col,
                "pretrain_losses": self.pretrain_losses_,
                "mask_ratio": self.mask_ratio,
                "pretrain_epochs": self.pretrain_epochs,
                "epochs": self.epochs, "lr": self.lr,
                "pretrain_lr": self.pretrain_lr,
                "freeze_backbone": self.freeze_backbone,
                "max_length": self.max_length, "batch_size": self.batch_size,
                "random_state": self.random_state}

    def udf_set_params(self, params: dict):
        import io
        self.label2id = params["label2id"]
        self.id2label = {int(k): v
                         for k, v in params["id2label"].items()}
        self.model_id = params["model_id"]
        self.text_col = params["text_col"]
        self.pretrain_losses_ = params["pretrain_losses"]
        self.mask_ratio = params["mask_ratio"]
        self.pretrain_epochs = params["pretrain_epochs"]
        self.epochs = params["epochs"]
        self.lr = params["lr"]
        self.pretrain_lr = params["pretrain_lr"]
        self.freeze_backbone = params["freeze_backbone"]
        self.max_length = params["max_length"]
        self.batch_size = params["batch_size"]
        self.random_state = params["random_state"]
        self.device = torch.device("cuda" if torch.cuda.is_available()
                                   else "cpu")
        buf = io.BytesIO(params["state_bytes"])
        state = torch.load(buf, map_location="cpu")
        self.tokenizer = None   # load 时从缓存重建
        encoder = self._load_tokenizer_encoder().to(self.device)
        encoder.load_state_dict(state["encoder"])
        hidden = encoder.out_dim
        self.head = nn.Linear(hidden, len(self.label2id)).to(self.device)
        self.head.load_state_dict(state["head"])
        self.encoder = encoder
        self.encoder.eval()
        self.head.eval()


class _TextEncoder(nn.Module):
    """transformers encoder + mean-pool + 投影（out_dim 为表征空间维度）。"""

    def __init__(self, base, hidden, out_dim):
        super().__init__()
        self.base = base
        self.out_dim = out_dim
        self.proj = nn.Linear(hidden, out_dim) \
            if out_dim != hidden else nn.Identity()

    def forward(self, input_ids, attention_mask):
        out = self.base(input_ids=input_ids, attention_mask=attention_mask)
        h = out.last_hidden_state          # (B, L, H)
        mask = attention_mask.unsqueeze(-1).float()
        pooled = (h * mask).sum(1) / mask.sum(1).clamp(min=1e-9)
        return self.proj(pooled)           # (B, out_dim)
