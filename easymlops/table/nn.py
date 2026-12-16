# -*- coding: utf-8 -*-
"""
表格神经网络 pipe（v0.2.6 新增，源自 Kaggle 优胜方案高频技术：NN on tabular +
entity/categorical embedding）。

约定:
    - 惰性导入 torch（未安装时给出明确报错）
    - 数值列自动标准化(缺失回填均值)；类别列自动 Embedding(未见/缺失→id 0)
    - 分类输出与 LGBMClassification 对齐(概率列列名=类别标签)；
      回归输出与 RegressionBase 对齐(pred_name 列)
    - 权重随 save/load 持久化(先恢复超参/编码器，再重建权重)
"""
import copy
import io

import numpy as np
import pandas as pd

from easymlops.table.core import *

dataframe_type = pd.DataFrame
dict_type = dict
series_type = pd.Series


class NNBase(TablePipeObjectBase):
    """表格神经网络基类：数值标准化 + 类别 Embedding + MLP，torch 惰性导入。"""

    def __init__(self, y=None, cols="all", categorical_cols=None, numeric_cols=None,
                 embedding_dim=8, hidden_dims=(256, 128), dropout=0.2,
                 epochs=20, batch_size=256, lr=1e-3, weight_decay=0.0,
                 random_state=42, loss="ce", focal_gamma=2.0, class_weight=None,
                 label_smoothing=0.0, early_stop_patience=None, eval_fraction=0.1,
                 **kwargs):
        super().__init__(skip_check_transform_type=True, **kwargs)
        self.y = copy.deepcopy(y)
        self.cols = cols
        self.categorical_cols = list(categorical_cols) if categorical_cols else None
        self.numeric_cols = list(numeric_cols) if numeric_cols else None
        self.embedding_dim = int(embedding_dim)
        self.hidden_dims = list(hidden_dims)
        self.dropout = float(dropout)
        self.epochs = int(epochs)
        self.batch_size = int(batch_size)
        self.lr = float(lr)
        self.weight_decay = float(weight_decay)
        self.random_state = int(random_state)
        self.loss = loss if loss in ("ce", "focal") else "ce"
        self.focal_gamma = float(focal_gamma)
        self.class_weight = copy.deepcopy(class_weight)
        self.label_smoothing = float(label_smoothing)
        # early stopping（v0.2.19，第五波语料热度 44/21）：None 关闭；启用时从
        # 训练数据划出 eval_fraction 验证集，patience 轮验证 loss 无改善则停止
        # 并恢复最佳权重
        self.early_stop_patience = None if early_stop_patience is None \
            else int(early_stop_patience)
        self.eval_fraction = float(eval_fraction)
        self.task_ = "regression"
        # fit 时填充
        self.feature_cols_ = []
        self.cat_cols_ = []
        self.num_cols_ = []
        self.cat_encoders_ = {}     # col -> {value: id}，0 保留给未见/缺失
        self.num_stats_ = {}        # col -> {"mean": m, "std": s}
        self.torch_model = None

    # ---- 数据准备 ----
    def _resolve_feature_cols(self, s: dataframe_type):
        if str(self.cols) == "all" or self.cols is None or \
                (isinstance(self.cols, list) and len(self.cols) == 0):
            return s.columns.tolist()
        if isinstance(self.cols, list) and self.cols and isinstance(self.cols[0], (tuple, list)):
            return [c[0] for c in self.cols]
        return list(self.cols)

    def _split_cols(self, s: dataframe_type, feature_cols):
        if self.categorical_cols is not None and self.numeric_cols is not None:
            return list(self.numeric_cols), list(self.categorical_cols)
        numeric, categorical = [], []
        for c in feature_cols:
            if np.issubdtype(s[c].dtype, np.number):
                numeric.append(c)
            else:
                categorical.append(c)
        if self.numeric_cols is not None:
            numeric = list(self.numeric_cols)
        if self.categorical_cols is not None:
            categorical = list(self.categorical_cols)
        return numeric, categorical

    def _learn_prep(self, s: dataframe_type):
        self.feature_cols_ = self._resolve_feature_cols(s)
        self.num_cols_, self.cat_cols_ = self._split_cols(s, self.feature_cols_)
        self.num_stats_ = {c: {"mean": float(s[c].mean()), "std": float(s[c].std() or 1.0)}
                           for c in self.num_cols_}
        self.cat_encoders_ = {}
        for c in self.cat_cols_:
            values = s[c].fillna("__nan__").astype(str).unique().tolist()
            self.cat_encoders_[c] = {v: i + 1 for i, v in enumerate(values)}

    def _num_array(self, s: dataframe_type) -> np.ndarray:
        cols = []
        for c in self.num_cols_:
            stats = self.num_stats_[c]
            values = pd.to_numeric(s[c], errors="coerce").fillna(stats["mean"])
            std = stats["std"] if stats["std"] else 1.0
            cols.append(((values - stats["mean"]) / std).to_numpy(dtype=np.float32))
        if not cols:
            return np.zeros((len(s), 0), dtype=np.float32)
        return np.stack(cols, axis=1)

    def _cat_array(self, s: dataframe_type) -> np.ndarray:
        cols = []
        for c in self.cat_cols_:
            encoder = self.cat_encoders_[c]
            values = s[c].fillna("__nan__").astype(str)
            cols.append(values.map(encoder).fillna(0).to_numpy(dtype=np.int64))
        if not cols:
            return np.zeros((len(s), 0), dtype=np.int64)
        return np.stack(cols, axis=1)

    # ---- 模型 ----
    def _build_model(self, out_dim: int):
        import torch
        import torch.nn as nn

        cat_vocabs = [len(self.cat_encoders_[c]) + 1 for c in self.cat_cols_]
        input_dim = len(self.num_cols_) + self.embedding_dim * len(cat_vocabs)

        class TabularMLP(nn.Module):
            def __init__(self, vocabs, embedding_dim, n_numeric, hidden_dims, dropout, out_dim):
                super().__init__()
                self.embeddings = nn.ModuleList([nn.Embedding(v, embedding_dim) for v in vocabs])
                net_input = n_numeric + embedding_dim * len(vocabs)
                layers = []
                prev = net_input
                for h in hidden_dims:
                    layers += [nn.Linear(prev, h), nn.ReLU(), nn.Dropout(dropout)]
                    prev = h
                layers.append(nn.Linear(prev, out_dim))
                self.mlp = nn.Sequential(*layers)

            def forward(self, num_x, cat_x):
                if len(self.embeddings) > 0:
                    embs = [emb(cat_x[:, i]) for i, emb in enumerate(self.embeddings)]
                    features = torch.cat([num_x] + embs, dim=1)
                else:
                    features = num_x
                return self.mlp(features)

        return TabularMLP(cat_vocabs, self.embedding_dim, len(self.num_cols_),
                          self.hidden_dims, self.dropout, out_dim)

    def _train(self, x_num: np.ndarray, x_cat: np.ndarray, targets: np.ndarray, out_dim: int,
               tracker=None, pretrained_model=None):
        import torch
        import torch.nn as nn
        torch.manual_seed(self.random_state)
        np.random.seed(self.random_state)
        device = "cuda" if torch.cuda.is_available() else "cpu"
        self.device = device
        if pretrained_model is not None:
            # 预训练模型注入(如 TabularJEPA 两阶段): 跳过随机初始化
            self.torch_model = pretrained_model.to(device)
        else:
            self.torch_model = self._build_model(out_dim).to(device)
        weight_t = None
        if self.task_ == "classification" and self.class_weight:
            weight_t = torch.FloatTensor(
                [self.class_weight.get(i, 1.0) for i in range(out_dim)]).to(device)
        if self.task_ == "classification":
            targets_ndim = np.asarray(targets).ndim
            if targets_ndim == 1 and self.label_smoothing > 0:
                # label smoothing: 硬标签转平滑软标签, 走软标签 CE 路径
                n_cls = out_dim
                onehot = np.eye(n_cls, dtype=np.float32)[
                    np.asarray(targets, dtype=np.int64)]
                eps = self.label_smoothing
                targets = onehot * (1.0 - eps) + eps / n_cls
                targets_ndim = 2
            if targets_ndim == 2:
                # 软标签交叉熵(蒸馏): -sum(p * log_softmax(output))
                targets_t = torch.FloatTensor(np.asarray(targets, dtype=np.float32))

                def criterion(output, target):
                    log_probs = torch.log_softmax(output, dim=1)
                    return -(target * log_probs).sum(dim=1).mean()
            else:
                if self.loss == "focal":
                    gamma = self.focal_gamma

                    def criterion(output, target_idx):
                        log_probs = torch.log_softmax(output, dim=1)
                        log_p_t = log_probs.gather(1, target_idx.unsqueeze(1)).squeeze(1)
                        p_t = log_p_t.exp()
                        batch_loss = -((1 - p_t) ** gamma) * log_p_t
                        if weight_t is not None:
                            batch_loss = batch_loss * weight_t[target_idx]
                        return batch_loss.mean()
                else:
                    criterion = nn.CrossEntropyLoss(weight=weight_t)
                targets_t = torch.LongTensor(np.asarray(targets, dtype=np.int64))
        else:
            criterion = nn.MSELoss()
            targets_t = torch.FloatTensor(targets)
        # 冻结的参数(如 TabularJEPA 预训练 trunk 线性探测)不进优化器
        trainable = [p for p in self.torch_model.parameters() if p.requires_grad]
        if not trainable:
            raise Exception("no trainable parameters (all frozen)")
        optimizer = torch.optim.Adam(trainable, lr=self.lr,
                                     weight_decay=self.weight_decay)
        # early stopping: 划验证集
        eval_t = None
        if self.early_stop_patience is not None and len(x_num) >= 20:
            rng_es = np.random.RandomState(self.random_state)
            idx = rng_es.permutation(len(x_num))
            n_eval = max(1, int(len(x_num) * self.eval_fraction))
            eval_idx, fit_idx = idx[:n_eval], idx[n_eval:]
            eval_t = {"num": torch.FloatTensor(x_num[eval_idx]).to(device),
                      "cat": torch.LongTensor(x_cat[eval_idx]).to(device),
                      "y": targets_t[eval_idx].to(device)}
            num_t = torch.FloatTensor(x_num[fit_idx]).to(device)
            cat_t = torch.LongTensor(x_cat[fit_idx]).to(device)
            target_t = targets_t[fit_idx].to(device)
            n = len(fit_idx)
        else:
            num_t = torch.FloatTensor(x_num).to(device)
            cat_t = torch.LongTensor(x_cat).to(device)
            target_t = targets_t.to(device)
            n = len(x_num)
        best_loss, best_state, bad_epochs = None, None, 0
        self.torch_model.train()
        for epoch in range(self.epochs):
            perm = torch.randperm(n, device=device)
            epoch_loss, n_batches = 0.0, 0
            for start in range(0, n, self.batch_size):
                idx = perm[start:start + self.batch_size]
                optimizer.zero_grad()
                output = self.torch_model(num_t[idx], cat_t[idx])
                loss = criterion(output, target_t[idx])
                loss.backward()
                optimizer.step()
                epoch_loss += float(loss.detach())
                n_batches += 1
            epoch_loss /= max(n_batches, 1)
            if tracker is not None:
                tracker.log({"loss": epoch_loss}, step=epoch + 1)
            if eval_t is not None:
                self.torch_model.eval()
                with torch.no_grad():
                    eval_out = self.torch_model(eval_t["num"], eval_t["cat"])
                    eval_loss = float(criterion(eval_out, eval_t["y"]))
                self.torch_model.train()
                if tracker is not None:
                    tracker.log({"eval_loss": eval_loss}, step=epoch + 1)
                if best_loss is None or eval_loss < best_loss - 1e-6:
                    best_loss, bad_epochs = eval_loss, 0
                    best_state = {k: v.clone() for k, v in
                                  self.torch_model.state_dict().items()}
                else:
                    bad_epochs += 1
                    if bad_epochs >= self.early_stop_patience:
                        break
        if best_state is not None:
            self.torch_model.load_state_dict(best_state)   # 恢复最佳权重
        self.torch_model.eval()

    def udf_get_params(self) -> dict_type:
        return {"loss": self.loss, "focal_gamma": self.focal_gamma,
                "class_weight": self.class_weight,
                "label_smoothing": self.label_smoothing,
                "early_stop_patience": self.early_stop_patience,
                "eval_fraction": self.eval_fraction}

    def udf_set_params(self, params: dict_type):
        self.loss = params["loss"]
        self.focal_gamma = params["focal_gamma"]
        self.class_weight = params["class_weight"]
        self.label_smoothing = params["label_smoothing"]
        self.early_stop_patience = params["early_stop_patience"]
        self.eval_fraction = params["eval_fraction"]

    def _predict_output(self, s: dataframe_type) -> np.ndarray:
        import torch
        if self.torch_model is None:
            raise Exception("model is not fitted, call fit before transform")
        num_x = self._num_array(s)
        cat_x = self._cat_array(s)
        self.torch_model.eval()   # 关闭 Dropout, 保证加载后与训练结束行为一致
        with torch.no_grad():
            output = self.torch_model(torch.FloatTensor(num_x).to(self.device),
                                      torch.LongTensor(cat_x).to(self.device))
        if self.task_ == "classification":
            return torch.softmax(output, dim=1).cpu().numpy()
        return output.cpu().numpy().reshape(-1)

    # ---- 序列化 ----
    def export_onnx(self, path: str, sample_df: dataframe_type):
        """导出 torch 模型为 ONNX（双输入 num_x/cat_x，动态 batch），
        供无 torch 环境的部署推理（onnxruntime）。

        Args:
            path: 输出 .onnx 路径
            sample_df: 一行样例 DataFrame（决定 dummy 输入维度，须含全部特征列）
        """
        import torch
        if self.torch_model is None:
            raise Exception("model is not fitted, call fit before export_onnx")
        if sample_df is None or len(sample_df) == 0:
            raise Exception("export_onnx requires a non-empty sample_df")
        num_x = self._num_array(sample_df).astype(np.float32)
        cat_x = self._cat_array(sample_df).astype(np.int64)
        self.torch_model.eval()
        torch.onnx.export(
            self.torch_model,
            (torch.FloatTensor(num_x), torch.LongTensor(cat_x)),
            path,
            input_names=["num_x", "cat_x"],
            output_names=["output"],
            dynamic_axes={"num_x": {0: "batch"}, "cat_x": {0: "batch"},
                          "output": {0: "batch"}},
            opset_version=13)
        return path

    def _dl_state_bytes(self) -> bytes:
        import torch
        buffer = io.BytesIO()
        torch.save(self.torch_model.state_dict(), buffer)
        return buffer.getvalue()

    def _dl_load_state_bytes(self, data: bytes):
        import torch
        buffer = io.BytesIO(data)
        self.torch_model.load_state_dict(torch.load(buffer, map_location="cpu"))

    # ---- 训练入口 ----
    def udf_fit(self, s: dataframe_type, **kwargs):
        from easymlops.core.tracker import pop_tracker
        tracker = pop_tracker(kwargs)
        try:
            import torch  # noqa: F401
        except ImportError:
            raise Exception("TabularMLP requires torch: pip install torch")
        self._learn_prep(s)
        if self.task_ == "classification":
            targets = self.y.map(self.label2id).to_numpy(dtype=np.int64)
            out_dim = self.num_class
        else:
            targets = np.asarray(self.y, dtype=np.float32)
            out_dim = 1
        self._train(self._num_array(s), self._cat_array(s), targets, out_dim,
                    tracker=tracker)
        return self


class TabularMLPClassification(NNBase):
    """
    表格 MLP 分类（v0.2.6 新增）：数值列标准化 + 类别列 Embedding + MLP，
    输出各类别概率（列名=类别标签，与 LGBMClassification 对齐）。

    Args:
        y: 目标变量（构造时绑定）
        cols: 特征列；"all"/None 表示全部列
        categorical_cols / numeric_cols: 显式指定列类型；None 时按 dtype 自动划分
        embedding_dim: 类别 Embedding 维度
        hidden_dims: MLP 隐藏层维度
        dropout: Dropout 比例
        epochs / batch_size / lr / weight_decay: 训练超参
        random_state: 随机种子
        **kwargs: 其他父类参数

    Example:
        >>> from easymlops.table.nn import TabularMLPClassification
        >>> pipe = TabularMLPClassification(y=y_train, epochs=20)
        >>> pipe.fit(train_df)
        >>> probs = pipe.transform(test_df)   # 概率列（列名=类别标签）
    """

    def __init__(self, y=None, **kwargs):
        super().__init__(y=y, **kwargs)
        self.task_ = "classification"
        self.id2label = {}
        self.label2id = {}
        self.num_class = None
        if self.y is not None:
            for idx, label in enumerate(self.y.value_counts().index):
                self.id2label[idx] = label
                self.label2id[label] = idx
            self.y = self.y.apply(lambda x: self.label2id.get(x))
            self.num_class = len(self.id2label)

    def udf_transform(self, s: dataframe_type, **kwargs) -> dataframe_type:
        probs = self._predict_output(s)
        return pd.DataFrame(probs, columns=[self.id2label[i] for i in range(self.num_class)],
                            index=s.index)

    def udf_transform_single(self, s: dict_type, **kwargs) -> dict_type:
        row = pd.DataFrame([s])
        probs = self._predict_output(row)[0]
        return {self.id2label[i]: float(probs[i]) for i in range(self.num_class)}

    def udf_get_params(self) -> dict_type:
        return {"id2label": self.id2label, "label2id": self.label2id,
                "num_class": self.num_class,
                "cat_cols_": self.cat_cols_, "num_cols_": self.num_cols_,
                "cat_encoders_": self.cat_encoders_, "num_stats_": self.num_stats_,
                "categorical_cols": self.categorical_cols, "numeric_cols": self.numeric_cols,
                "embedding_dim": self.embedding_dim, "hidden_dims": self.hidden_dims,
                "dropout": self.dropout,
                "model_state": self._dl_state_bytes() if self.torch_model is not None else None}

    def udf_set_params(self, params: dict_type):
        self.cat_cols_ = params["cat_cols_"]
        self.num_cols_ = params["num_cols_"]
        self.cat_encoders_ = params["cat_encoders_"]
        self.num_stats_ = params["num_stats_"]
        self.categorical_cols = params["categorical_cols"]
        self.numeric_cols = params["numeric_cols"]
        self.id2label = params["id2label"]
        self.label2id = params["label2id"]
        self.num_class = params["num_class"]
        self.embedding_dim = params["embedding_dim"]
        self.hidden_dims = params["hidden_dims"]
        self.dropout = params["dropout"]
        if params["model_state"] is not None:
            self.task_ = "classification"
            self.device = "cpu"
            self.torch_model = self._build_model(self.num_class)
            self._dl_load_state_bytes(params["model_state"])


class TabularMLPRegression(NNBase):
    """
    表格 MLP 回归（v0.2.6 新增）：输出单列预测（pred_name 列，默认 "pred"，
    与 RegressionBase 对齐）。

    Example:
        >>> from easymlops.table.nn import TabularMLPRegression
        >>> pipe = TabularMLPRegression(y=y_train, epochs=20)
        >>> pipe.fit(train_df)
        >>> preds = pipe.transform(test_df)   # pred 列
    """

    def __init__(self, y=None, pred_name="pred", **kwargs):
        super().__init__(y=y, **kwargs)
        self.task_ = "regression"
        self.pred_name = pred_name

    def udf_transform(self, s: dataframe_type, **kwargs) -> dataframe_type:
        values = self._predict_output(s)
        return pd.DataFrame({self.pred_name: values}, index=s.index)

    def udf_transform_single(self, s: dict_type, **kwargs) -> dict_type:
        row = pd.DataFrame([s])
        values = self._predict_output(row)
        return {self.pred_name: float(values[0])}

    def udf_get_params(self) -> dict_type:
        return {"pred_name": self.pred_name,
                "cat_cols_": self.cat_cols_, "num_cols_": self.num_cols_,
                "cat_encoders_": self.cat_encoders_, "num_stats_": self.num_stats_,
                "categorical_cols": self.categorical_cols, "numeric_cols": self.numeric_cols,
                "embedding_dim": self.embedding_dim, "hidden_dims": self.hidden_dims,
                "dropout": self.dropout,
                "model_state": self._dl_state_bytes() if self.torch_model is not None else None}

    def udf_set_params(self, params: dict_type):
        self.pred_name = params["pred_name"]
        self.cat_cols_ = params["cat_cols_"]
        self.num_cols_ = params["num_cols_"]
        self.cat_encoders_ = params["cat_encoders_"]
        self.num_stats_ = params["num_stats_"]
        self.categorical_cols = params["categorical_cols"]
        self.numeric_cols = params["numeric_cols"]
        self.embedding_dim = params["embedding_dim"]
        self.hidden_dims = params["hidden_dims"]
        self.dropout = params["dropout"]
        if params["model_state"] is not None:
            self.task_ = "regression"
            self.device = "cpu"
            self.torch_model = self._build_model(1)
            self._dl_load_state_bytes(params["model_state"])


def _sparsemax(z, dim=-1):
    """稀疏投影(TabNet 特征掩码用), 纯 torch 向量ized sparsemax。"""
    import torch
    z_sorted, _ = torch.sort(z, dim=dim, descending=True)
    k = torch.arange(1, z.size(dim) + 1, device=z.device, dtype=z.dtype).unsqueeze(0)
    cumsum = torch.cumsum(z_sorted, dim=dim)
    support = (k * z_sorted - cumsum + 1.0) > 0
    k_z = support.sum(dim=dim, keepdim=True).clamp(min=1)
    cumsum_k = torch.gather(cumsum, dim, (k_z.long() - 1).clamp(min=0))
    tau = (cumsum_k - 1.0) / k_z
    return torch.clamp(z - tau, min=0.0)


def _build_tabnet_module(cat_vocabs, embedding_dim, n_numeric,
                         n_d, n_a, n_steps, gamma, out_dim):
    """构建 TabNet 风格网络: sparsemax 特征选择 + 多步决策 + 输出聚合。"""
    import torch
    import torch.nn as nn

    class _GLU(nn.Module):
        def forward(self, x):
            out, gate = x.chunk(2, dim=1)
            return out * torch.sigmoid(gate)

    class _FCBlock(nn.Module):
        """FC -> LayerNorm -> GLU（LayerNorm 兼容任意 batch size）"""

        def __init__(self, in_dim, out_dim):
            super().__init__()
            self.fc = nn.Linear(in_dim, out_dim * 2)
            self.norm = nn.LayerNorm(out_dim * 2)
            self.glu = _GLU()

        def forward(self, x):
            return self.glu(self.norm(self.fc(x)))

    class _AttentiveTransformer(nn.Module):
        def __init__(self, in_dim, n_features):
            super().__init__()
            self.fc = nn.Linear(in_dim, n_features)
            self.norm = nn.LayerNorm(n_features)

        def forward(self, a, prior):
            return _sparsemax(self.norm(self.fc(a)) * prior, dim=1)

    class TabNetModule(nn.Module):
        def __init__(self):
            super().__init__()
            self.embeddings = nn.ModuleList(
                [nn.Embedding(v, embedding_dim) for v in cat_vocabs])
            n_features = n_numeric + embedding_dim * len(cat_vocabs)
            self.n_d = n_d
            self.n_steps = n_steps
            self.gamma = gamma
            self.init_fc = _FCBlock(n_features, n_d + n_a)
            self.feature_steps = nn.ModuleList(
                [_FCBlock(n_features, n_d + n_a) for _ in range(n_steps)])
            self.attentives = nn.ModuleList(
                [_AttentiveTransformer(n_a, n_features) for _ in range(n_steps)])
            self.final_fc = nn.Linear(n_d, out_dim)

        def forward(self, num_x, cat_x):
            if len(self.embeddings) > 0:
                embs = [emb(cat_x[:, i]) for i, emb in enumerate(self.embeddings)]
                x = torch.cat([num_x] + embs, dim=1)
            else:
                x = num_x
            prior = torch.ones_like(x)
            # 初始特征变换: 取注意力部分(n_d 部分为首个决策的无效输出, 丢弃)
            init_out = self.init_fc(x)
            a = init_out[:, self.n_d:]
            aggregated = torch.zeros(x.size(0), self.n_d, device=x.device)
            for step in range(self.n_steps):
                mask = self.attentives[step](a, prior)
                prior = prior * (self.gamma - mask)
                masked = mask * x
                step_out = self.feature_steps[step](masked)
                d, a = step_out[:, :self.n_d], step_out[:, self.n_d:]
                aggregated = aggregated + torch.relu(d)
            return self.final_fc(aggregated)

    return TabNetModule()


class TabNetClassification(TabularMLPClassification):
    """
    TabNet 风格分类模型（v0.2.7 新增，简化实现）：sparsemax 稀疏特征选择掩码 +
    多步决策 + 残差特征变换 + 输出聚合。复用 TabularMLP 的数据准备/训练/持久化
    管线，仅重写网络结构。

    Args:
        y: 目标变量（构造时绑定）
        n_d: 决策输出维度
        n_a: 注意力输出维度
        n_steps: 决策步数
        gamma: 掩码松弛系数（先验尺度）
        其余参数同 TabularMLPClassification（hidden_dims 为父类持久化字段，TabNet 不使用）

    Example:
        >>> from easymlops.table.nn import TabNetClassification
        >>> pipe = TabNetClassification(y=y_train, n_steps=3, epochs=15)
        >>> pipe.fit(train_df)
    """

    def __init__(self, y=None, n_d=16, n_a=16, n_steps=3, gamma=1.3, **kwargs):
        super().__init__(y=y, **kwargs)
        self.n_d = int(n_d)
        self.n_a = int(n_a)
        self.n_steps = max(1, int(n_steps))
        self.gamma = float(gamma)

    def _build_model(self, out_dim: int):
        return _build_tabnet_module(
            cat_vocabs=[len(self.cat_encoders_[c]) + 1 for c in self.cat_cols_],
            embedding_dim=self.embedding_dim, n_numeric=len(self.num_cols_),
            n_d=self.n_d, n_a=self.n_a, n_steps=self.n_steps,
            gamma=self.gamma, out_dim=out_dim)

    def udf_get_params(self) -> dict:
        params = super().udf_get_params()
        params.update({"n_d": self.n_d, "n_a": self.n_a,
                       "n_steps": self.n_steps, "gamma": self.gamma})
        return params

    def udf_set_params(self, params: dict):
        # 先恢复结构超参, 再走父类(内部按超参重建权重)
        self.n_d = params["n_d"]
        self.n_a = params["n_a"]
        self.n_steps = params["n_steps"]
        self.gamma = params["gamma"]
        super().udf_set_params(params)


class TabNetRegression(TabularMLPRegression):
    """TabNet 风格回归模型（v0.2.7 新增）：输出 pred_name 列，其余同 TabNetClassification。"""

    def __init__(self, y=None, n_d=16, n_a=16, n_steps=3, gamma=1.3, **kwargs):
        super().__init__(y=y, **kwargs)
        self.n_d = int(n_d)
        self.n_a = int(n_a)
        self.n_steps = max(1, int(n_steps))
        self.gamma = float(gamma)

    def _build_model(self, out_dim: int):
        return _build_tabnet_module(
            cat_vocabs=[len(self.cat_encoders_[c]) + 1 for c in self.cat_cols_],
            embedding_dim=self.embedding_dim, n_numeric=len(self.num_cols_),
            n_d=self.n_d, n_a=self.n_a, n_steps=self.n_steps,
            gamma=self.gamma, out_dim=out_dim)

    def udf_get_params(self) -> dict:
        params = super().udf_get_params()
        params.update({"n_d": self.n_d, "n_a": self.n_a,
                       "n_steps": self.n_steps, "gamma": self.gamma})
        return params

    def udf_set_params(self, params: dict):
        self.n_d = params["n_d"]
        self.n_a = params["n_a"]
        self.n_steps = params["n_steps"]
        self.gamma = params["gamma"]
        super().udf_set_params(params)
