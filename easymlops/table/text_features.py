# -*- coding: utf-8 -*-
"""
文本特征 pipe（v0.2.5 新增，源自 Kaggle 优胜方案高频技术挖掘：TF-IDF/SVD 文本特征）。

约定:
    - 惰性导入 sklearn（TfidfVectorizer / TruncatedSVD）
    - fit 时记录文本列缺失填充值与词表，transform 追加压缩特征列
"""
import numpy as np
import pandas as pd

from easymlops.table.core import *

dataframe_type = pd.DataFrame
dict_type = dict


class TextTfidfSvd(TablePipeObjectBase):
    """
    文本列 → TF-IDF → TruncatedSVD 压缩特征（v0.2.5 新增）。

    对自由文本列（如备注、描述）生成低维稠密向量并追加为数值特征列，
    使表格管道（LGBM 等）能够消费文本信息。

    Args:
        cols: 文本列名列表（必填，至少 1 列）
        n_components: SVD 输出维度（默认 8）
        tfidf_params: 透传 TfidfVectorizer 的参数（如 {"max_features": 2000, "ngram_range": (1, 2)}）
        drop_origin_cols: 是否删除原文本列（默认 False）
        prefix: 输出列前缀（默认 f"{col}_svd_"）
        fillna_value: 文本缺失填充值

    Example:
        >>> from easymlops.table.text_features import TextTfidfSvd
        >>> pipe = TextTfidfSvd(cols=["remark"], n_components=8)
        >>> pipe.fit(train_df)
        >>> result = pipe.transform(test_df)   # 追加 remark_svd_0..7 列
    """

    def __init__(self, cols, n_components=8, tfidf_params=None, drop_origin_cols=False,
                 prefix=None, fillna_value="", **kwargs):
        super().__init__(**kwargs)
        self.cols = [cols] if isinstance(cols, str) else list(cols)
        if len(self.cols) == 0:
            raise Exception("TextTfidfSvd requires at least one text col")
        self.n_components = int(n_components)
        self.tfidf_params = tfidf_params or {}
        self.drop_origin_cols = drop_origin_cols
        self.prefix = prefix
        self.fillna_value = fillna_value
        self.tfidf_models_ = {}   # col -> TfidfVectorizer
        self.svd_models_ = {}     # col -> TruncatedSVD
        self.output_cols_ = []    # 生成的特征列名

    def _output_prefix(self, col):
        return self.prefix if self.prefix is not None else "{}_svd_".format(col)

    def udf_fit(self, s: dataframe_type, **kwargs):
        from sklearn.decomposition import TruncatedSVD
        from sklearn.feature_extraction.text import TfidfVectorizer
        for col in self.cols:
            if col not in s.columns:
                raise Exception("col {} not in input".format(col))
            texts = s[col].fillna(self.fillna_value).astype(str)
            tfidf = TfidfVectorizer(**self.tfidf_params)
            matrix = tfidf.fit_transform(texts)
            n_components = min(self.n_components, matrix.shape[1] - 1, len(texts) - 1)
            n_components = max(1, n_components)
            svd = TruncatedSVD(n_components=n_components, random_state=42)
            svd.fit(matrix)
            self.tfidf_models_[col] = tfidf
            self.svd_models_[col] = svd
            self.output_cols_.extend(
                ["{}{}".format(self._output_prefix(col), i) for i in range(n_components)])
        return self

    def udf_transform(self, s: dataframe_type, **kwargs) -> dataframe_type:
        if not self.tfidf_models_:
            raise Exception("TextTfidfSvd is not fitted, call fit before transform")
        result = s.copy()
        for col in self.cols:
            if col not in result.columns:
                raise Exception("col {} not in input".format(col))
            texts = result[col].fillna(self.fillna_value).astype(str)
            matrix = self.tfidf_models_[col].transform(texts)
            reduced = self.svd_models_[col].transform(matrix)
            for i in range(reduced.shape[1]):
                result["{}{}".format(self._output_prefix(col), i)] = reduced[:, i]
        if self.drop_origin_cols:
            result = result.drop(columns=[c for c in self.cols if c in result.columns])
        return result

    def udf_transform_single(self, s: dict_type, **kwargs) -> dict_type:
        if not self.tfidf_models_:
            raise Exception("TextTfidfSvd is not fitted, call fit before transform")
        result = dict(s)
        for col in self.cols:
            if col not in result:
                raise Exception("col {} not in input".format(col))
            text = self.fillna_value if result[col] is None else str(result[col])
            matrix = self.tfidf_models_[col].transform([text])
            reduced = self.svd_models_[col].transform(matrix)[0]
            for i in range(len(reduced)):
                result["{}{}".format(self._output_prefix(col), i)] = float(reduced[i])
        if self.drop_origin_cols:
            for col in self.cols:
                result.pop(col, None)
        return result

    def udf_get_params(self) -> dict_type:
        return {"cols": self.cols, "n_components": self.n_components,
                "tfidf_params": self.tfidf_params, "drop_origin_cols": self.drop_origin_cols,
                "prefix": self.prefix, "fillna_value": self.fillna_value,
                "tfidf_models_": self.tfidf_models_, "svd_models_": self.svd_models_,
                "output_cols_": self.output_cols_}

    def udf_set_params(self, params: dict_type):
        self.cols = params["cols"]
        self.n_components = params["n_components"]
        self.tfidf_params = params["tfidf_params"]
        self.drop_origin_cols = params["drop_origin_cols"]
        self.prefix = params["prefix"]
        self.fillna_value = params["fillna_value"]
        self.tfidf_models_ = params["tfidf_models_"]
        self.svd_models_ = params["svd_models_"]
        self.output_cols_ = params["output_cols_"]


class TextStatsFeatures(TablePipeObjectBase):
    """
    文本统计特征（v0.2.7 新增，源自 Kaggle: string statistical features）：
    为文本列追加轻量统计特征——字符长度/词数/数字占比/大写占比。
    无需训练，纯函数变换。

    Args:
        cols: 文本列名列表（必填）
        drop_origin_cols: 是否删除原文本列（默认 False）

    Example:
        >>> from easymlops.table.text_features import TextStatsFeatures
        >>> pipe = TextStatsFeatures(cols=["remark"])
        >>> result = pipe.fit_transform(train_df)   # 追加 remark_len/remark_words/... 列
    """

    def __init__(self, cols, drop_origin_cols=False, **kwargs):
        super().__init__(**kwargs)
        self.cols = [cols] if isinstance(cols, str) else list(cols)
        if len(self.cols) == 0:
            raise Exception("TextStatsFeatures requires at least one text col")
        self.drop_origin_cols = drop_origin_cols

    def _stats_frame(self, s: dataframe_type):
        stats = {}
        for col in self.cols:
            text = s[col].fillna("").astype(str)
            length = text.str.len().clip(lower=1)
            stats["{}_len".format(col)] = text.str.len().astype(float)
            stats["{}_words".format(col)] = text.str.split().str.len().astype(float)
            stats["{}_digit_ratio".format(col)] = text.str.count(r"\d") / length
            stats["{}_upper_ratio".format(col)] = text.str.count(r"[A-Z]") / length
        return pd.DataFrame(stats, index=s.index)

    def udf_fit(self, s: dataframe_type, **kwargs):
        return self

    def udf_transform(self, s: dataframe_type, **kwargs) -> dataframe_type:
        result = s.copy()
        for name, values in self._stats_frame(s).items():
            result[name] = values
        if self.drop_origin_cols:
            result = result.drop(columns=[c for c in self.cols if c in result.columns])
        return result

    def udf_transform_single(self, s: dict_type, **kwargs) -> dict_type:
        import re as _re
        for col in self.cols:
            text = "" if s.get(col) is None else str(s[col])
            length = max(len(text), 1)
            s["{}_len".format(col)] = float(len(text))
            s["{}_words".format(col)] = float(len(text.split()))
            s["{}_digit_ratio".format(col)] = len(_re.findall(r"\d", text)) / length
            s["{}_upper_ratio".format(col)] = len(_re.findall(r"[A-Z]", text)) / length
        if self.drop_origin_cols:
            for col in self.cols:
                s.pop(col, None)
        return s


class TextEmbeddingPipe(TablePipeObjectBase):
    """
    文本语义嵌入特征（v0.2.15 新增）：文本列 → 预训练句向量（transformers
    AutoModel mean pooling），补齐文本特征三板斧的语义层
    （TextStats 统计 → TextTfidfSvd 词袋 → TextEmbedding 语义）。

    模型懒加载；save/load 持久化配置，load 后按恢复参数重建模型。
    输出列：`{col}_emb_{i}`（i=0..dim-1），可选 L2 归一化（余弦检索友好）。

    Args:
        cols: 文本列；None 表示全部 object 列
        model_name: HF 模型名（推荐 "sentence-transformers/all-MiniLM-L6-v2"
                    英文 ~90MB / "BAAI/bge-small-zh-v1.5" 中文 ~100MB，
                    均为 encoder 模型，CPU 可跑）
        max_length: 分词截断长度
        batch_size: 批量编码大小
        normalize: 是否 L2 归一化
        device: "cpu"/"cuda"，None 自动
        **kwargs: 其他父类参数

    Example:
        >>> from easymlops.table.text_features import TextEmbeddingPipe
        >>> pipe = TextEmbeddingPipe(cols=["text"],
        ...                          model_name="sentence-transformers/all-MiniLM-L6-v2")
        >>> pipe.fit(df)
        >>> out = pipe.transform(df)   # 追加 text_emb_0 ... text_emb_383 列
    """

    def __init__(self, cols, model_name="sentence-transformers/all-MiniLM-L6-v2",
                 max_length=128, batch_size=32, normalize=True, device=None, **kwargs):
        super().__init__(**kwargs)
        self.cols = [cols] if isinstance(cols, str) else list(cols)
        if len(self.cols) == 0:
            raise Exception("TextEmbeddingPipe requires at least one text col")
        self.model_name = model_name
        self.max_length = int(max_length)
        self.batch_size = int(batch_size)
        self.normalize = bool(normalize)
        self.device = device
        self._tokenizer = None
        self._model = None

    def _load_model(self):
        if self._model is None:
            try:
                import torch
                from transformers import AutoModel, AutoTokenizer
            except ImportError:
                raise ImportError("TextEmbeddingPipe requires transformers+torch: "
                                  "pip install transformers torch")
            self._tokenizer = AutoTokenizer.from_pretrained(self.model_name)
            self._model = AutoModel.from_pretrained(self.model_name)
            if self.device is None:
                self.device = "cuda" if torch.cuda.is_available() else "cpu"
            self._model.to(self.device)
            self._model.eval()
        return self._model

    def _encode(self, texts):
        """批量编码 → (n, dim) numpy。"""
        import torch
        model = self._load_model()
        vectors = []
        with torch.no_grad():
            for start in range(0, len(texts), self.batch_size):
                batch = [t if isinstance(t, str) else "" for t in texts[start:start + self.batch_size]]
                encoded = self._tokenizer(batch, padding=True, truncation=True,
                                          max_length=self.max_length,
                                          return_tensors="pt").to(self.device)
                output = model(**encoded)
                # mean pooling(含 attention mask 加权)
                hidden = output.last_hidden_state
                mask = encoded["attention_mask"].unsqueeze(-1).float()
                summed = (hidden * mask).sum(dim=1)
                counts = mask.sum(dim=1).clamp(min=1e-9)
                mean = (summed / counts).cpu().numpy()
                vectors.append(mean)
        vec = np.concatenate(vectors, axis=0).astype(float)
        if self.normalize:
            norm = np.linalg.norm(vec, axis=1, keepdims=True)
            vec = vec / np.clip(norm, 1e-9, None)
        return vec

    def udf_fit(self, s: dataframe_type, **kwargs):
        self._load_model()   # 触发模型加载/下载
        return self

    def udf_transform(self, s: dataframe_type, **kwargs) -> dataframe_type:
        result = s.copy()
        for col in self.cols:
            vec = self._encode(list(s[col].fillna("")))
            for i in range(vec.shape[1]):
                result["{}_emb_{}".format(col, i)] = vec[:, i]
        return result

    def udf_transform_single(self, s: dict_type, **kwargs) -> dict_type:
        result = dict(s)
        for col in self.cols:
            vec = self._encode([s.get(col, "")])[0]
            for i in range(len(vec)):
                result["{}_emb_{}".format(col, i)] = float(vec[i])
        return result

    def udf_get_params(self) -> dict_type:
        return {"model_name": self.model_name, "max_length": self.max_length,
                "batch_size": self.batch_size, "normalize": self.normalize,
                "device": self.device}

    def udf_set_params(self, params: dict_type):
        self.model_name = params["model_name"]
        self.max_length = params["max_length"]
        self.batch_size = params["batch_size"]
        self.normalize = params["normalize"]
        self.device = params["device"]
        self._tokenizer = None
        self._model = None   # load 后按恢复的参数重建模型
