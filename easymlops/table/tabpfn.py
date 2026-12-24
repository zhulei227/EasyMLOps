# -*- coding: utf-8 -*-
"""
TabPFN：表格基础模型（先验式 transformer，纯推理零训练，v0.2.21 新增）。

基于 Prior Data Fits Networks（TabPFN v2 前身架构），在小表格数据
（≤10k 行 / ≤100 特征）上零训练直接推理，对标/超越梯度提升：
  - fit：仅做标签编码与数据暂存（无梯度训练）
  - transform：TabPFN transformer 前向，输出概率/预测（契约同 NNBase 系）
  - save/load：持久化标签映射与推理配置（模型权重由 tabpfn 包内置缓存）

约束（TabPFN 架构限制）：训练样本 ≤10k、特征 ≤100、类别 ≤10。
依赖：tabpfn>=2.0（pip install tabpfn==2.0.9，需 python>=3.9；要求
torch>=2.1，与框架 pin 的 torch 2.4.1 兼容）。

Example:
    >>> from easymlops.table.tabpfn import TabPFNClassification
    >>> pipe = TabPFNClassification(y=y_train)
    >>> pipe.fit(train_df)
    >>> probs = pipe.transform(test_df)   # 概率列（列名=类别标签）
"""

import copy
import numpy as np
import pandas as pd

from easymlops.table.core.pipe import TablePipeObjectBase


class TabPFNClassification(TablePipeObjectBase):
    """表格基础模型分类（TabPFN，零训练推理）。

    Args:
        y: 训练标签（pd.Series），fit 时绑定
        cols / categorical_cols / numeric_cols: 特征列选择（同框架惯例）
        device: 推理设备（默认 cpu）
        inference_precision: tabpfn 推理精度（默认自动）
    """

    def __init__(self, y=None, cols="all", categorical_cols=None,
                 numeric_cols=None, device="cpu", random_state=42, **kwargs):
        super().__init__(**kwargs)
        self.y = copy.deepcopy(y)
        self.cols = cols
        self.categorical_cols = list(categorical_cols) if categorical_cols else None
        self.numeric_cols = list(numeric_cols) if numeric_cols else None
        self.device = device
        self.random_state = int(random_state)
        self.task_ = "classification"
        self.id2label = {}
        self.label2id = {}
        self.num_class = None
        if self.y is not None:
            # 注意: 必须按 sorted 顺序编码——TabPFN 内部 classes_ 为排序序,
            # value_counts 顺序会导致概率列语义镜像（坑: 与 NNBase 不同）
            for idx, label in enumerate(sorted(self.y.dropna().unique(),
                                               key=lambda v: str(v))):
                self.id2label[idx] = label
                self.label2id[label] = idx
            self.y = self.y.apply(lambda x: self.label2id.get(x))
            self.num_class = len(self.id2label)
        self._train_X = None
        self._train_y = None
        # fit 时填充
        self.feature_cols_ = []
        self.num_cols_ = []
        self.cat_cols_ = []
        self.tabpfn_model = None

    # ---- 特征处理（复用 NNBase 同构逻辑：数值标准化 + 类别编码） ----

    def _resolve_feature_cols(self, s):
        if self.cols == "all":
            return list(s.columns)
        return list(self.cols)

    def _split_cols(self, s, feature_cols):
        num = [c for c in feature_cols
               if pd.api.types.is_numeric_dtype(s[c])]
        cat = [c for c in feature_cols if c not in num]
        if self.numeric_cols:
            num = [c for c in num if c in self.numeric_cols]
        if self.categorical_cols:
            cat = [c for c in cat if c in self.categorical_cols]
        return num, cat

    def _learn_prep(self, s):
        self.feature_cols_ = self._resolve_feature_cols(s)
        self.num_cols_, self.cat_cols_ = self._split_cols(s, self.feature_cols_)
        self.num_stats_ = {c: {"mean": float(s[c].mean()),
                               "std": float(s[c].std() or 1.0)}
                           for c in self.num_cols_}
        self.cat_encoders_ = {}
        for c in self.cat_cols_:
            values = s[c].dropna().unique().tolist()
            self.cat_encoders_[c] = {v: i + 1 for i, v in enumerate(values)}

    def _num_array(self, s):
        arr = []
        for c in self.num_cols_:
            st = self.num_stats_[c]
            arr.append((s[c].fillna(st["mean"]).astype(np.float32)
                        - st["mean"]) / st["std"])
        for c in self.cat_cols_:
            enc = self.cat_encoders_[c]
            arr.append(s[c].map(lambda v: enc.get(v, 0))
                       .fillna(0).astype(np.float32))
        if not arr:
            raise Exception("TabPFN requires at least one feature column")
        return np.stack(arr, axis=1)

    # ---- 框架接口 ----

    def fit(self, s: pd.DataFrame, **kwargs):
        self._learn_prep(s)
        self.input_col_names = list(s.columns)
        self.output_col_names = list(self.id2label.values())
        if self.y is None:
            raise Exception("TabPFNClassification requires y (constructor)")
        X = self._num_array(s)
        y = np.asarray(self.y, dtype=np.int64)
        try:
            from tabpfn import TabPFNClassifier
        except ImportError:
            raise Exception(
                "TabPFNClassification requires tabpfn: pip install tabpfn==2.0.9")
        self.tabpfn_model = TabPFNClassifier(
            device=self.device, random_state=self.random_state)
        self.tabpfn_model.fit(X, y)
        self._train_X, self._train_y = X, y   # 零训练模型无权重可存, save/load 需重放
        return self

    def _predict_proba(self, s):
        if self.tabpfn_model is None:
            raise Exception("model is not fitted, call fit before transform")
        X = self._num_array(s)
        return self.tabpfn_model.predict_proba(X)

    def transform(self, s: pd.DataFrame, **kwargs) -> pd.DataFrame:
        probs = self._predict_proba(s)
        # 列序以 tabpfn classes_ 为准（排序序）
        cols = [self.id2label[int(c)]
                for c in getattr(self.tabpfn_model, "classes_",
                                 range(self.num_class))]
        return pd.DataFrame(probs, columns=cols, index=s.index)

    def transform_single(self, s: dict, **kwargs) -> dict:
        row = pd.DataFrame([s])
        probs = self._predict_proba(row)[0]
        idx = int(np.argmax(probs))
        return {"label": self.id2label[idx], "confidence": float(probs[idx])}

    def udf_get_params(self) -> dict:
        return {"label2id": self.label2id,
                "id2label": {str(k): v for k, v in self.id2label.items()},
                "num_class": self.num_class,
                "feature_cols_": self.feature_cols_,
                "num_cols_": self.num_cols_, "cat_cols_": self.cat_cols_,
                "num_stats_": self.num_stats_,
                "cat_encoders_": self.cat_encoders_,
                "device": self.device, "random_state": self.random_state,
                "train_X": self._train_X, "train_y": self._train_y}

    def udf_set_params(self, params: dict):
        self.label2id = params["label2id"]
        self.id2label = {int(k): v for k, v in params["id2label"].items()}
        self.num_class = params["num_class"]
        self.feature_cols_ = params["feature_cols_"]
        self.num_cols_ = params["num_cols_"]
        self.cat_cols_ = params["cat_cols_"]
        self.num_stats_ = params["num_stats_"]
        self.cat_encoders_ = params["cat_encoders_"]
        self.device = params["device"]
        self.random_state = params["random_state"]
        # 零训练模型无独立权重——重放 fit（TabPFN fit 即推理准备）
        from tabpfn import TabPFNClassifier
        self.tabpfn_model = TabPFNClassifier(
            device=self.device, random_state=self.random_state)
        if params.get("train_X") is not None:
            self.tabpfn_model.fit(params["train_X"], params["train_y"])
        self._train_X = params.get("train_X")
        self._train_y = params.get("train_y")


class TabPFNRegression(TablePipeObjectBase):
    """表格基础模型回归（TabPFN，零训练推理）。"""

    def __init__(self, y=None, cols="all", categorical_cols=None,
                 numeric_cols=None, device="cpu", random_state=42, **kwargs):
        super().__init__(**kwargs)
        self.y = copy.deepcopy(y)
        self.cols = cols
        self.categorical_cols = list(categorical_cols) if categorical_cols else None
        self.numeric_cols = list(numeric_cols) if numeric_cols else None
        self.device = device
        self.random_state = int(random_state)
        self.task_ = "regression"
        self.feature_cols_ = []
        self.num_cols_ = []
        self.cat_cols_ = []
        self.tabpfn_model = None
        self._train_X = None
        self._train_y = None

    def _resolve_feature_cols(self, s):
        if self.cols == "all":
            return list(s.columns)
        return list(self.cols)

    def _split_cols(self, s, feature_cols):
        num = [c for c in feature_cols
               if pd.api.types.is_numeric_dtype(s[c])]
        cat = [c for c in feature_cols if c not in num]
        if self.numeric_cols:
            num = [c for c in num if c in self.numeric_cols]
        if self.categorical_cols:
            cat = [c for c in cat if c in self.categorical_cols]
        return num, cat

    def _learn_prep(self, s):
        self.feature_cols_ = self._resolve_feature_cols(s)
        self.num_cols_, self.cat_cols_ = self._split_cols(s, self.feature_cols_)
        self.num_stats_ = {c: {"mean": float(s[c].mean()),
                               "std": float(s[c].std() or 1.0)}
                           for c in self.num_cols_}
        self.cat_encoders_ = {}
        for c in self.cat_cols_:
            values = s[c].dropna().unique().tolist()
            self.cat_encoders_[c] = {v: i + 1 for i, v in enumerate(values)}

    def _num_array(self, s):
        arr = []
        for c in self.num_cols_:
            st = self.num_stats_[c]
            arr.append((s[c].fillna(st["mean"]).astype(np.float32)
                        - st["mean"]) / st["std"])
        for c in self.cat_cols_:
            enc = self.cat_encoders_[c]
            arr.append(s[c].map(lambda v: enc.get(v, 0))
                       .fillna(0).astype(np.float32))
        if not arr:
            raise Exception("TabPFN requires at least one feature column")
        return np.stack(arr, axis=1)

    def fit(self, s: pd.DataFrame, **kwargs):
        self._learn_prep(s)
        self.input_col_names = list(s.columns)
        self.output_col_names = ["pred"]
        if self.y is None:
            raise Exception("TabPFNRegression requires y (constructor)")
        X = self._num_array(s)
        y = np.asarray(self.y, dtype=np.float32)
        try:
            from tabpfn import TabPFNRegressor
        except ImportError:
            raise Exception(
                "TabPFNRegression requires tabpfn: pip install tabpfn==2.0.9")
        self.tabpfn_model = TabPFNRegressor(
            device=self.device, random_state=self.random_state)
        self.tabpfn_model.fit(X, y)
        self._train_X, self._train_y = X, y
        return self

    def _predict(self, s):
        if self.tabpfn_model is None:
            raise Exception("model is not fitted, call fit before transform")
        X = self._num_array(s)
        return self.tabpfn_model.predict(X)

    def transform(self, s: pd.DataFrame, **kwargs) -> pd.DataFrame:
        return pd.DataFrame({"pred": self._predict(s)}, index=s.index)

    def transform_single(self, s: dict, **kwargs) -> dict:
        row = pd.DataFrame([s])
        return {"pred": float(self._predict(row)[0])}

    def udf_get_params(self) -> dict:
        return {"feature_cols_": self.feature_cols_,
                "num_cols_": self.num_cols_, "cat_cols_": self.cat_cols_,
                "num_stats_": self.num_stats_,
                "cat_encoders_": self.cat_encoders_,
                "device": self.device, "random_state": self.random_state,
                "train_X": self._train_X, "train_y": self._train_y}

    def udf_set_params(self, params: dict):
        self.feature_cols_ = params["feature_cols_"]
        self.num_cols_ = params["num_cols_"]
        self.cat_cols_ = params["cat_cols_"]
        self.num_stats_ = params["num_stats_"]
        self.cat_encoders_ = params["cat_encoders_"]
        self.device = params["device"]
        self.random_state = params["random_state"]
        from tabpfn import TabPFNRegressor
        self.tabpfn_model = TabPFNRegressor(
            device=self.device, random_state=self.random_state)
        if params.get("train_X") is not None:
            self.tabpfn_model.fit(params["train_X"], params["train_y"])
        self._train_X = params.get("train_X")
        self._train_y = params.get("train_y")
