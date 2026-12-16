# -*- coding: utf-8 -*-
"""
Vision JEPA：图像 / 视频的自监督表征预训练 + 分类（v0.2.21 新增）。

轻量实现（纯 torch，零新依赖），面向框架内嵌的图像/帧序列自监督场景：
  - IJEPAClassification：图像 patch 网格遮蔽（随机 30% patch 置 0）
    → CNN encoder → predictor 在表征空间预测 EMA target 对完整图像的表征
  - VJEPAClassification：视频帧序列——帧级 CNN 编码 + 随机帧遮蔽
    （置 0 帧）+ 时序 mean-pool → 表征空间预测 EMA target
  - 下游均为冻结 trunk + 线性分类头（线性探测范式）

输入约定：
  - I-JEPA: (N, H, W, C) uint8/float 数组（transform 接单图 (H, W, C)）
  - V-JEPA: (N, T, H, W, C) 帧序列数组
"""

import numpy as np
import pandas as pd
import torch
import torch.nn as nn

from easymlops.table.core.pipe import TablePipeObjectBase


def _vision_jepa_pretrain(self, X_tensor):
    """共享预训练循环：patch/帧遮蔽 → 表征空间预测 EMA target。

    self 需提供: _build_encoder(out_dim), jepa_ema, jepa_pretrain_epochs,
    jepa_pretrain_lr, batch_size, _mask_batch(X), device
    """
    self.device = torch.device("cuda" if torch.cuda.is_available()
                               else "cpu")
    pre_model = self._build_encoder(self.jepa_hidden_dims[-1]).to(self.device)
    ema_model = self._build_encoder(self.jepa_hidden_dims[-1]).to(self.device)
    ema_model.load_state_dict(pre_model.state_dict())
    for p in ema_model.parameters():
        p.requires_grad_(False)
    predictor = nn.Sequential(
        nn.Linear(self.jepa_hidden_dims[-1], self.jepa_hidden_dims[-1]),
        nn.GELU(),
        nn.Linear(self.jepa_hidden_dims[-1],
                  self.jepa_hidden_dims[-1])).to(self.device)

    opt = torch.optim.AdamW(list(pre_model.parameters()) +
                            list(predictor.parameters()),
                            lr=self.jepa_pretrain_lr)
    losses = []
    n = X_tensor.shape[0]
    pre_model.train()
    predictor.train()
    for ep in range(self.jepa_pretrain_epochs):
        perm = torch.randperm(n, device=self.device)
        ep_loss, n_b = 0.0, 0
        for i in range(0, n, self.batch_size):
            idx = perm[i:i + self.batch_size]
            b_full = X_tensor[idx]
            b_ctx = self._mask_batch(b_full.clone())   # 遮蔽副本
            opt.zero_grad()
            s_ctx = pre_model(b_ctx)
            with torch.no_grad():
                s_tgt = ema_model(b_full)
            loss = nn.functional.mse_loss(predictor(s_ctx), s_tgt)
            # VicReg 风格方差正则: 防止表征塌缩（遮蔽落在大片背景/常数
            # 区域时遮蔽无信息损失, predictor 会退化成恒等映射）
            var_penalty = nn.functional.relu(
                1.0 - s_ctx.std(dim=0)).mean()
            loss = loss + self.collapse_weight * var_penalty
            loss.backward()
            opt.step()
            with torch.no_grad():
                d = ema_model.state_dict()
                for k, v in pre_model.state_dict().items():
                    d[k].mul_(self.jepa_ema).add_(v, alpha=1 - self.jepa_ema)
                ema_model.load_state_dict(d)
            ep_loss += float(loss.detach())
            n_b += 1
        losses.append(ep_loss / max(1, n_b))

    pre_model.load_state_dict(ema_model.state_dict())
    return pre_model, losses


def _vision_jepa_transfer(self, pre_model, target_model):
    """迁移 trunk 权重并冻结（除 final 分类层），返回迁移数。"""
    pre_state = pre_model.state_dict()
    tgt_state = target_model.state_dict()
    with torch.no_grad():
        for k, v in pre_state.items():
            if k in tgt_state and tgt_state[k].shape == v.shape:
                tgt_state[k].copy_(v)
    target_model.load_state_dict(tgt_state)
    n_frozen = 0
    for k, p in target_model.named_parameters():
        if "head" not in k:
            p.requires_grad_(False)
            n_frozen += 1
    return n_frozen


class IJEPAClassification(TablePipeObjectBase):
    """图像 JEPA 自监督预训练 → 分类。

    Example:
        >>> from easymlops.vision.jepa import IJEPAClassification
        >>> pipe = IJEPAClassification(pretrain_epochs=5, epochs=40)
        >>> pipe.pretrain(images)               # (N, H, W, C) 无标注
        >>> pipe.fit(labeled_images, y=labels)  # 少量标注微调
        >>> out = pipe.transform(test_image)    # 单图 (H, W, C)
    """

    def __init__(self, image_size=32, patch_size=8, mask_ratio=0.3,
                 hidden_dims=(64,), pretrain_epochs=60, epochs=40,
                 lr=1e-2, pretrain_lr=1e-3, jepa_ema=0.99, batch_size=16,
                 collapse_weight=5.0, labels=None, random_state=42, **kwargs):
        super().__init__(**kwargs)
        self.image_size = int(image_size)
        self.patch_size = int(patch_size)
        self.mask_ratio = float(mask_ratio)
        self.hidden_dims = tuple(hidden_dims)
        self.jepa_hidden_dims = tuple(hidden_dims)
        self.pretrain_epochs = int(pretrain_epochs)
        self.epochs = int(epochs)
        self.lr = float(lr)
        self.jepa_pretrain_lr = float(pretrain_lr)
        self.jepa_ema = float(jepa_ema)
        self.batch_size = int(batch_size)
        self.random_state = int(random_state)
        self.jepa_pretrain_epochs = self.pretrain_epochs
        self.collapse_weight = float(collapse_weight)
        self.device = torch.device("cuda" if torch.cuda.is_available()
                                   else "cpu")
        self.torch_model = None
        self.label2id = {}
        self.id2label = {}
        self.pretrain_losses_ = []
        self._labels_arg = labels

    def _build_encoder(self, out_dim):
        """CNN trunk + GAP + 投影（out_dim 表征维度）。"""
        d = self.hidden_dims[-1]

        class _CNN(nn.Module):
            def __init__(s, c_in, hidden, out):
                super().__init__()
                s.features = nn.Sequential(
                    nn.Conv2d(c_in, hidden, 3, padding=1), nn.ReLU(),
                    nn.MaxPool2d(2),
                    nn.Conv2d(hidden, hidden, 3, padding=1), nn.ReLU(),
                    nn.MaxPool2d(2),
                    nn.Conv2d(hidden, hidden, 3, padding=1), nn.ReLU(),
                    nn.AdaptiveAvgPool2d(4))
                s.proj = nn.Linear(hidden * 16, out)

            def forward(s, x):
                # (B, H, W, C) -> (B, C, H, W)
                x = x.permute(0, 3, 1, 2).float()
                h = s.features(x).flatten(1)
                return s.proj(h)

        return _CNN(3, d, out_dim)

    def _mask_batch(self, x):
        """随机遮蔽 ~30% patch 网格（置 0）。x: (B, H, W, C)。"""
        B, H, W, C = x.shape
        gh = H // self.patch_size
        gw = W // self.patch_size
        n_patches = gh * gw
        k = max(1, int(n_patches * self.mask_ratio))
        out = x.clone()
        for b in range(B):
            ids = torch.randperm(n_patches, device=x.device)[:k]
            for pid in ids:
                r, c = divmod(int(pid), gw)
                r0, c0 = r * self.patch_size, c * self.patch_size
                out[b, r0:r0 + self.patch_size,
                    c0:c0 + self.patch_size, :] = 0
        return out

    def _prep(self, images):
        """(N, H, W, C) 数组 → tensor，尺寸对齐 image_size。"""
        arr = np.asarray(images)
        if arr.ndim == 3:
            arr = arr[None]
        if arr.shape[1] != self.image_size or arr.shape[2] != self.image_size:
            resized = np.zeros((arr.shape[0], self.image_size,
                                self.image_size, arr.shape[3]),
                               dtype=np.float32)
            for i in range(arr.shape[0]):
                im = arr[i]
                h, w = im.shape[:2]
                ys = (np.linspace(0, h - 1, self.image_size)).astype(int)
                xs = (np.linspace(0, w - 1, self.image_size)).astype(int)
                resized[i] = im[ys][:, xs]
            arr = resized
        return torch.FloatTensor(arr).to(self.device)

    def pretrain(self, images):
        """无标注图像上跑 JEPA 预训练。"""
        torch.manual_seed(self.random_state)
        X = self._prep(images)
        pre_model, self.pretrain_losses_ = _vision_jepa_pretrain(self, X)
        self._pretrained_state = {k: v.cpu().clone()
                                  for k, v in pre_model.state_dict().items()}
        return self

    def fit(self, images, y=None, **kwargs):
        """有标注图像微调（若调过 pretrain() 则迁移其权重）。"""
        torch.manual_seed(self.random_state)
        X = self._prep(images)
        y_series = pd.Series(y).reset_index(drop=True)
        labels = sorted(y_series.dropna().unique().tolist(),
                        key=lambda v: str(v))
        self.id2label = {i: l for i, l in enumerate(labels)}
        self.label2id = {l: i for i, l in self.id2label.items()}
        out_dim = len(labels)

        if getattr(self, "_pretrained_state", None) is not None:
            model = self._build_encoder(self.jepa_hidden_dims[-1]).to(self.device)
            model.load_state_dict(self._pretrained_state)
            self.pretrain_losses_ = self._jepa_pretrain_losses_ \
                if hasattr(self, "_jepa_pretrain_losses_") else []
        else:
            model, self.pretrain_losses_ = _vision_jepa_pretrain(self, X)

        head = nn.Linear(self.jepa_hidden_dims[-1], out_dim).to(self.device)
        # trunk = model 除 proj；组装推理模型
        trunk_state = {k: v for k, v in model.state_dict().items()}
        trunk = model
        trunk.eval()
        head.train()
        y_ids = torch.LongTensor([self.label2id[v]
                                  for v in y_series.tolist()]).to(self.device)
        opt = torch.optim.AdamW(head.parameters(), lr=self.lr)
        criterion = nn.CrossEntropyLoss()
        with torch.no_grad():
            feats = model(X)
        for ep in range(self.epochs):
            opt.zero_grad()
            loss = criterion(head(feats), y_ids)
            loss.backward()
            opt.step()
        head.eval()

        class _Inference(nn.Module):
            def __init__(s, enc, hd):
                super().__init__()
                s.enc = enc
                s.hd = hd

            def forward(s, x):
                return s.hd(s.enc(x))

        self.torch_model = _Inference(model, head).eval()
        self.head_ = head
        return self

    def transform(self, images, **kwargs):
        self.torch_model.eval()
        X = self._prep(images)
        with torch.no_grad():
            probs = torch.softmax(self.torch_model(X), -1).cpu().numpy()
        labels = [self.id2label[int(i)] for i in np.argmax(probs, axis=1)]
        return pd.DataFrame({"label": labels,
                             "confidence": np.max(probs, axis=1)})

    def udf_get_params(self) -> dict:
        import io
        buf = io.BytesIO()
        torch.save(self.torch_model.state_dict(), buf)
        return {"state_bytes": buf.getvalue(),
                "label2id": self.label2id,
                "id2label": {str(k): v for k, v in self.id2label.items()},
                "image_size": self.image_size, "patch_size": self.patch_size,
                "mask_ratio": self.mask_ratio,
                "hidden_dims": list(self.hidden_dims),
                "pretrain_losses": self.pretrain_losses_,
                "pretrain_epochs": self.pretrain_epochs,
                "epochs": self.epochs, "lr": self.lr,
                "jepa_ema": self.jepa_ema, "batch_size": self.batch_size,
                "random_state": self.random_state}

    def udf_set_params(self, params: dict):
        import io
        self.label2id = params["label2id"]
        self.id2label = {int(k): v for k, v in params["id2label"].items()}
        self.image_size = params["image_size"]
        self.patch_size = params["patch_size"]
        self.mask_ratio = params["mask_ratio"]
        self.hidden_dims = tuple(params["hidden_dims"])
        self.jepa_hidden_dims = tuple(params["hidden_dims"])
        self.pretrain_losses_ = params["pretrain_losses"]
        self.pretrain_epochs = params["pretrain_epochs"]
        self.epochs = params["epochs"]
        self.lr = params["lr"]
        self.jepa_ema = params["jepa_ema"]
        self.batch_size = params["batch_size"]
        self.random_state = params["random_state"]
        self.device = torch.device("cuda" if torch.cuda.is_available()
                                   else "cpu")
        buf = io.BytesIO(params["state_bytes"])
        state = torch.load(buf, map_location="cpu")
        full = self._build_encoder(self.jepa_hidden_dims[-1]).to(self.device)
        # 重建推理模型（encoder trunk + head）
        n_cls = len(self.label2id)
        head = nn.Linear(self.jepa_hidden_dims[-1], n_cls).to(self.device)
        head.load_state_dict({
            "weight": state["hd.weight"], "bias": state["hd.bias"]})
        enc_state = {k.replace("enc.", ""): v
                     for k, v in state.items() if k.startswith("enc.")}
        full.load_state_dict(enc_state)

        class _Inference(nn.Module):
            def __init__(s, enc, hd):
                super().__init__()
                s.enc = enc
                s.hd = hd

            def forward(s, x):
                return s.hd(s.enc(x))

        self.torch_model = _Inference(full, head).eval()
        self.head_ = head


class VJEPAClassification(TablePipeObjectBase):
    """视频（帧序列）JEPA 自监督预训练 → 分类。

    机制：随机遮蔽 ~30% 帧（置 0）→ 帧级 CNN 编码 + 时序 mean-pool
    → predictor 预测 EMA target 对完整帧序列的表征。

    Example:
        >>> from easymlops.vision.jepa import VJEPAClassification
        >>> pipe = VJEPAClassification(pretrain_epochs=5, epochs=40)
        >>> pipe.pretrain(videos)               # (N, T, H, W, C)
        >>> pipe.fit(labeled_videos, y=labels)
        >>> out = pipe.transform(test_video)    # (T, H, W, C)
    """

    def __init__(self, frames=8, image_size=32, mask_ratio=0.3,
                 hidden_dims=(64,), pretrain_epochs=60, epochs=40,
                 lr=1e-2, pretrain_lr=1e-3, jepa_ema=0.99, batch_size=8,
                 collapse_weight=5.0, random_state=42, **kwargs):
        super().__init__(**kwargs)
        self.frames = int(frames)
        self.image_size = int(image_size)
        self.mask_ratio = float(mask_ratio)
        self.hidden_dims = tuple(hidden_dims)
        self.jepa_hidden_dims = tuple(hidden_dims)
        self.pretrain_epochs = int(pretrain_epochs)
        self.epochs = int(epochs)
        self.lr = float(lr)
        self.jepa_pretrain_lr = float(pretrain_lr)
        self.jepa_ema = float(jepa_ema)
        self.batch_size = int(batch_size)
        self.random_state = int(random_state)
        self.jepa_pretrain_epochs = self.pretrain_epochs
        self.collapse_weight = float(collapse_weight)
        self.device = torch.device("cuda" if torch.cuda.is_available()
                                   else "cpu")
        self.torch_model = None
        self.label2id = {}
        self.id2label = {}
        self.pretrain_losses_ = []

    def _build_encoder(self, out_dim):
        d = self.hidden_dims[-1]

        class _FrameCNN(nn.Module):
            """帧级 CNN 编码 + 时序 mean-pool。"""

            def __init__(s, c_in, hidden, out):
                super().__init__()
                s.features = nn.Sequential(
                    nn.Conv2d(c_in, hidden, 3, padding=1), nn.ReLU(),
                    nn.MaxPool2d(2),
                    nn.Conv2d(hidden, hidden, 3, padding=1), nn.ReLU(),
                    nn.AdaptiveAvgPool2d(4))
                s.proj = nn.Linear(hidden * 16, out)

            def forward(s, x):
                # (B, T, H, W, C) → (B*T, C, H, W) → 帧特征 → 时序池化
                B, T = x.shape[:2]
                xf = x.reshape(B * T, *x.shape[2:]).permute(0, 3, 1, 2).float()
                h = s.features(xf).flatten(1)             # (B*T, hidden)
                h = h.reshape(B, T, -1).mean(dim=1)       # 时序 mean-pool
                return s.proj(h)

        return _FrameCNN(3, d, out_dim)

    def _mask_batch(self, x):
        """随机遮蔽 ~30% 帧（整帧置 0）。x: (B, T, H, W, C)。"""
        B, T = x.shape[:2]
        k = max(1, int(T * self.mask_ratio))
        out = x.clone()
        for b in range(B):
            ids = torch.randperm(T, device=x.device)[:k]
            out[b, ids] = 0
        return out

    def _prep(self, videos):
        arr = np.asarray(videos)
        if arr.ndim == 4:
            arr = arr[None]
        if arr.shape[2] != self.image_size or arr.shape[3] != self.image_size:
            resized = np.zeros((arr.shape[0], arr.shape[1], self.image_size,
                                self.image_size, arr.shape[4]),
                               dtype=np.float32)
            for i in range(arr.shape[0]):
                for t in range(arr.shape[1]):
                    im = arr[i, t]
                    h, w = im.shape[:2]
                    ys = (np.linspace(0, h - 1, self.image_size)).astype(int)
                    xs = (np.linspace(0, w - 1, self.image_size)).astype(int)
                    resized[i, t] = im[ys][:, xs]
            arr = resized
        return torch.FloatTensor(arr).to(self.device)

    def pretrain(self, videos):
        torch.manual_seed(self.random_state)
        X = self._prep(videos)
        pre_model, self.pretrain_losses_ = _vision_jepa_pretrain(self, X)
        self._pretrained_state = {k: v.cpu().clone()
                                  for k, v in pre_model.state_dict().items()}
        return self

    def fit(self, videos, y=None, **kwargs):
        torch.manual_seed(self.random_state)
        X = self._prep(videos)
        y_series = pd.Series(y).reset_index(drop=True)
        labels = sorted(y_series.dropna().unique().tolist(),
                        key=lambda v: str(v))
        self.id2label = {i: l for i, l in enumerate(labels)}
        self.label2id = {l: i for i, l in self.id2label.items()}
        out_dim = len(labels)

        if getattr(self, "_pretrained_state", None) is not None:
            model = self._build_encoder(self.jepa_hidden_dims[-1]).to(self.device)
            model.load_state_dict(self._pretrained_state)
        else:
            model, self.pretrain_losses_ = _vision_jepa_pretrain(self, X)
        model.eval()
        head = nn.Linear(self.jepa_hidden_dims[-1], out_dim).to(self.device)
        head.train()
        y_ids = torch.LongTensor([self.label2id[v]
                                  for v in y_series.tolist()]).to(self.device)
        opt = torch.optim.AdamW(head.parameters(), lr=self.lr)
        criterion = nn.CrossEntropyLoss()
        with torch.no_grad():
            feats = model(X)
        for ep in range(self.epochs):
            opt.zero_grad()
            loss = criterion(head(feats), y_ids)
            loss.backward()
            opt.step()
        head.eval()

        class _Inference(nn.Module):
            def __init__(s, enc, hd):
                super().__init__()
                s.enc = enc
                s.hd = hd

            def forward(s, x):
                return s.hd(s.enc(x))

        self.torch_model = _Inference(model, head).eval()
        self.head_ = head
        return self

    def transform(self, videos, **kwargs):
        self.torch_model.eval()
        X = self._prep(videos)
        with torch.no_grad():
            probs = torch.softmax(self.torch_model(X), -1).cpu().numpy()
        labels = [self.id2label[int(i)] for i in np.argmax(probs, axis=1)]
        return pd.DataFrame({"label": labels,
                             "confidence": np.max(probs, axis=1)})

    def udf_get_params(self) -> dict:
        import io
        buf = io.BytesIO()
        torch.save(self.torch_model.state_dict(), buf)
        return {"state_bytes": buf.getvalue(),
                "label2id": self.label2id,
                "id2label": {str(k): v for k, v in self.id2label.items()},
                "frames": self.frames, "image_size": self.image_size,
                "mask_ratio": self.mask_ratio,
                "hidden_dims": list(self.hidden_dims),
                "pretrain_losses": self.pretrain_losses_,
                "pretrain_epochs": self.pretrain_epochs,
                "epochs": self.epochs, "lr": self.lr,
                "jepa_ema": self.jepa_ema, "batch_size": self.batch_size,
                "random_state": self.random_state}

    def udf_set_params(self, params: dict):
        import io
        self.label2id = params["label2id"]
        self.id2label = {int(k): v for k, v in params["id2label"].items()}
        self.frames = params["frames"]
        self.image_size = params["image_size"]
        self.mask_ratio = params["mask_ratio"]
        self.hidden_dims = tuple(params["hidden_dims"])
        self.jepa_hidden_dims = tuple(params["hidden_dims"])
        self.pretrain_losses_ = params["pretrain_losses"]
        self.pretrain_epochs = params["pretrain_epochs"]
        self.epochs = params["epochs"]
        self.lr = params["lr"]
        self.jepa_ema = params["jepa_ema"]
        self.batch_size = params["batch_size"]
        self.random_state = params["random_state"]
        self.device = torch.device("cuda" if torch.cuda.is_available()
                                   else "cpu")
        buf = io.BytesIO(params["state_bytes"])
        state = torch.load(buf, map_location="cpu")
        full = self._build_encoder(self.jepa_hidden_dims[-1]).to(self.device)
        n_cls = len(self.label2id)
        head = nn.Linear(self.jepa_hidden_dims[-1], n_cls).to(self.device)
        head.load_state_dict({
            "weight": state["hd.weight"], "bias": state["hd.bias"]})
        enc_state = {k.replace("enc.", ""): v
                     for k, v in state.items() if k.startswith("enc.")}
        full.load_state_dict(enc_state)

        class _Inference(nn.Module):
            def __init__(s, enc, hd):
                super().__init__()
                s.enc = enc
                s.hd = hd

            def forward(s, x):
                return s.hd(s.enc(x))

        self.torch_model = _Inference(full, head).eval()
        self.head_ = head
