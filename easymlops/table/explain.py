# -*- coding: utf-8 -*-
"""
PipeExplainer：三引擎 SHAP 可解释性接口（v0.2.21 新增）。

**零新依赖**——直接使用各 GBDT 引擎内置的 TreeSHAP 实现：
    - LightGBM:  model.predict(X, pred_contrib=True)   → (n, features+1)
    - XGBoost:   booster.predict(DMatrix, pred_contribs=True)
    - CatBoost:  model.get_feature_importance(Pool, type="ShapValues")

输出统一 DataFrame：每行一个样本，列为特征名 + `expected_value` 列
（SHAP 加和 = 模型原始输出的线性分解）。

支持已 fit 的 LGBMClassification/Regression、XGBClassification/Regression、
CatBoostClassification/Regression（按模型对象类型自动分发）。

Example:
    >>> from easymlops.table.explain import PipeExplainer
    >>> pipe = LGBMClassification(y=y_train).fit(train_df)
    >>> ex = PipeExplainer(pipe)
    >>> sv = ex.shap_values(test_df)        # DataFrame: 特征 SHAP 值
    >>> ex.top_features(test_df.iloc[:1])   # 单样本 top 特征贡献
"""

import numpy as np
import pandas as pd


class PipeExplainer(object):
    """GBDT 管线 SHAP 解释器（引擎原生 TreeSHAP，零额外依赖）。"""

    def __init__(self, pipe):
        """
        Args:
            pipe: 已 fit 的三引擎 Classification/Regression pipe
        """
        self.pipe = pipe
        self.engine = self._detect_engine(pipe)

    # ---- 引擎分发 ----

    def _detect_engine(self, pipe):
        if hasattr(pipe, "lgb_model") and pipe.lgb_model is not None:
            return "lightgbm"
        if hasattr(pipe, "xgb_model") and pipe.xgb_model is not None:
            return "xgboost"
        if hasattr(pipe, "cat_model") and pipe.cat_model is not None:
            return "catboost"
        raise Exception("PipeExplainer requires a fitted LGBM/XGB/CatBoost "
                        "pipe (no trained booster attribute found)")

    def _features(self, df):
        """pipe 的输入特征列（transform 前的数值矩阵）。"""
        # 框架 pipe 的特征列在 fit 时记录（数值化由框架内部处理）
        # 这里直接用 before/transform 等价路径: 取 udf_transform 前的数值化
        if hasattr(self.pipe, "transform") and hasattr(self.pipe, "input_col_names"):
            cols = self.pipe.input_col_names or list(df.columns)
        else:
            cols = list(df.columns)
        return df[cols]

    def _numeric_matrix(self, df):
        """特征数值矩阵：取 df 数值列。

        注意：SHAP 输入需与模型训练输入同分布——含类别列的数据请先过
        pipeline 数值化（编码后调 explain）；v1 仅直接取数值列。"""
        numeric = df.select_dtypes(include=[np.number])
        if numeric.shape[1] == 0:
            raise Exception("PipeExplainer requires numeric feature columns; "
                            "encode categorical columns first")
        return numeric

    # ---- 核心 ----

    def shap_values(self, df) -> pd.DataFrame:
        """返回 SHAP 值 DataFrame（列=特征名 + expected_value）。

        df 可为 DataFrame 或单行 Series（自动转置）。

        多分类引擎输出形状为 (n, classes×features+classes)——
        本接口返回二分类/回归的标准 (n, features+1)；多分类请使用
        raw 输出（`shap_raw`）。
        """
        if isinstance(df, pd.Series):
            df = df.to_frame().T
        raw = self.shap_raw(df)
        if raw.ndim == 3:   # 多分类 (n, classes, features+1) → 取类 1 或降维
            raise Exception(
                "multiclass SHAP shape {} detected - use shap_raw() and "
                "select class manually".format(raw.shape))
        feat_n = self._numeric_matrix(df).shape[1]
        if self.engine == "lightgbm" and raw.shape[1] == 2 * (feat_n + 1):
            half = feat_n + 1
            raw = raw[:, half:]   # LGBM 二分类: 两类 contrib 拼接, 取正类半段
        return self._to_frame(df, raw)

    def shap_raw(self, df: pd.DataFrame) -> np.ndarray:
        """引擎原生 SHAP 输出（不做形状归一）。"""
        X = self._numeric_matrix(df)
        if self.engine == "lightgbm":
            return self.pipe.lgb_model.predict(X, pred_contrib=True)
        if self.engine == "xgboost":
            import xgboost as xgb
            booster = self.pipe.xgb_model.get_booster()
            dmat = xgb.DMatrix(X)
            return booster.predict(dmat, pred_contribs=True)
        if self.engine == "catboost":
            from catboost import Pool
            pool = Pool(X)
            return self.pipe.cat_model.get_feature_importance(
                pool, type="ShapValues")
        raise Exception("unsupported engine: {}".format(self.engine))

    def _to_frame(self, df, raw):
        """(n, features+1) → DataFrame（列=特征名, 末列 expected_value）。"""
        feat_names = list(self._numeric_matrix(df).columns)
        if raw.shape[1] == len(feat_names) + 1:
            cols = feat_names + ["expected_value"]
        else:
            cols = ["f{}".format(i) for i in range(raw.shape[1])]
        return pd.DataFrame(raw, columns=cols, index=df.index)

    def top_features(self, df_or_row, k=5) -> pd.DataFrame:
        """单样本（或多样本首行）的 top-k 特征贡献（按 |shap| 排序）。

        df_or_row 可为 dict / 单行 Series / DataFrame。"""
        if isinstance(df_or_row, dict):
            df_or_row = pd.DataFrame([df_or_row])
        elif isinstance(df_or_row, pd.Series):
            df_or_row = df_or_row.to_frame().T
        sv = self.shap_values(df_or_row)
        first = sv.iloc[0] if len(sv) == 1 else sv.iloc[0]
        feat_cols = [c for c in sv.columns if c != "expected_value"]
        ranked = first[feat_cols].abs().sort_values(ascending=False)[:k]
        out = pd.DataFrame({
            "feature": ranked.index,
            "shap_value": [first[c] for c in ranked.index],
            "abs": ranked.values})
        return out.sort_values("abs", ascending=False).reset_index(drop=True)
