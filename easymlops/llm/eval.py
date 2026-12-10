# -*- coding: utf-8 -*-
"""
决策模型评估与校准（v0.2.14 新增）：对 DecisionModelPipe 的输出做质量评估与校准。

- DecisionModelEvaluator: 按题型评估——choice 准确率、noul AUC、score 等级 MAE，
  以及 **ECE（期望校准误差）** 与置信度分桶报告（Jev 生态核心指标：
  决策模型卖点是"校准概率"，ECE 直接度量可信度）
- TemperatureCalibrator: 温度缩放（temperature scaling）——在验证集上拟合温度 T
  最小化 NLL，把过度自信的概率拉回校准；fit 后可对任意概率重标定

评估输入为 pipe.transform 的展开列（无需访问引擎内部）。

Example:
    >>> from easymlops.llm import DecisionModelEvaluator, TemperatureCalibrator
    >>> ev = DecisionModelEvaluator(questions=QUESTIONS)
    >>> report = ev.evaluate(df, pipe_out, label_map={"intent": "label",
    ...                                               "is_angry": "angry"})
    >>> print(report["intent"]["accuracy"], report["intent"]["ece"])
    >>> calib = TemperatureCalibrator()
    >>> calib.fit(val_probs, val_labels)
    >>> calibrated = calib.transform(test_probs)
"""

import math

import numpy as np
import pandas as pd

__all__ = ["DecisionModelEvaluator", "TemperatureCalibrator"]


def expected_calibration_error(probs, labels, n_bins=10):
    """ECE = Σ (n_b/N) * |acc(b) - conf(b)|；labels 为 0/1，probs 为 P(true)。"""
    probs = np.asarray(probs, dtype=float)
    labels = np.asarray(labels, dtype=float)
    if len(probs) == 0:
        return 0.0, {}
    bins = np.linspace(0.0, 1.0, n_bins + 1)
    ece = 0.0
    bin_report = {}
    for i in range(n_bins):
        lo, hi = bins[i], bins[i + 1]
        mask = (probs > lo) & (probs <= hi) if i else (probs >= lo) & (probs <= hi)
        n = int(mask.sum())
        if n == 0:
            continue
        conf = float(probs[mask].mean())
        acc = float(labels[mask].mean())
        ece += n / len(probs) * abs(acc - conf)
        bin_report["[{:.1f},{:.1f})".format(lo, hi)] = {
            "count": n, "confidence": round(conf, 4), "accuracy": round(acc, 4)}
    return float(ece), bin_report


class TemperatureCalibrator(object):
    """温度缩放校准器（标准 logit 参数化）：p_cal = sigmoid(logit(p)/T)。

    T>1 时 logits 收缩、概率向 0.5 回收 = **降低自信**（过度自信模型校准后 T>1，
    与 temperature scaling 文献惯例一致）。
    """

    def __init__(self, max_iter=200, lr=0.05):
        self.temperature = 1.0
        self._max_iter = int(max_iter)
        self._lr = float(lr)

    @staticmethod
    def _apply(probs, temperature):
        p = np.clip(np.asarray(probs, dtype=float), 1e-6, 1 - 1e-6)
        z = np.log(p / (1 - p))
        return 1.0 / (1.0 + np.exp(-z / temperature))

    def fit(self, probs, labels):
        """在验证集上用数值梯度下降拟合温度 T（最小化 NLL）。"""
        p = np.clip(np.asarray(probs, dtype=float), 1e-6, 1 - 1e-6)
        labels = np.asarray(labels, dtype=float)
        if len(p) < 2:
            return self

        def nll(t):
            pc = self._apply(p, t)
            return float(-np.mean(labels * np.log(pc) +
                                  (1 - labels) * np.log(1 - pc)))

        t = 1.0
        for _ in range(self._max_iter):
            eps = 1e-3
            grad = (nll(t + eps) - nll(t - eps)) / (2 * eps)
            new_t = max(0.05, t - self._lr * grad)
            if abs(new_t - t) < 1e-5:
                t = new_t
                break
            t = new_t
        self.temperature = float(t)
        return self

    def transform(self, probs):
        return self._apply(probs, self.temperature)

    def get_params(self):
        return {"temperature": self.temperature}

    def set_params(self, params):
        self.temperature = float(params["temperature"])


class DecisionModelEvaluator(object):
    """按题型评估决策 pipe 输出（accuracy/AUC/MAE + ECE + 置信度分桶）。

    Args:
        questions: 与 DecisionModelPipe 相同的题目定义
        n_bins: ECE 分桶数
    """

    def __init__(self, questions, n_bins=10):
        self.questions = []
        for q in questions or []:
            if q.get("type") not in ("choice", "score", "noul"):
                raise Exception("question type must be choice/score/noul")
            self.questions.append(dict(q))
        self.n_bins = int(n_bins)

    def evaluate(self, df, out, label_map):
        """
        Args:
            df: 含标签列的原始数据
            out: pipe.transform 的输出（含展开概率列）
            label_map: {question_name: 标签列名}

        Returns:
            dict: {question_name: {metric..., "ece", "bins", "n"}}
        """
        report = {}
        for q in self.questions:
            name, qtype = q["name"], q["type"]
            col = label_map.get(name)
            if col is None:
                report[name] = {"type": qtype, "skipped": True}
                continue
            labels = df[col]
            if qtype == "choice":
                options = list(q["criteria"].keys())
                pred_col = "{}_pred".format(name)
                pred = out[pred_col]
                # 选中选项的概率列作为 confidence(逐行取对应列)
                conf = out.apply(
                    lambda row: row.get("{}_{}".format(name, row[pred_col])),
                    axis=1)
                conf = pd.to_numeric(conf, errors="coerce").fillna(0.0)
                correct = (pred.astype(str) == labels.astype(str)).astype(float)
                acc = float(correct.mean())
                ece, bins = expected_calibration_error(conf.values, correct.values,
                                                       self.n_bins)
                report[name] = {"type": qtype, "accuracy": round(acc, 4),
                                "ece": round(ece, 4), "bins": bins,
                                "n": int(len(out))}
            elif qtype == "score":
                levels = list(q["criteria"])
                pred = out["{}_pred".format(name)]
                pred_level = pred.map(lambda v: levels.index(v)
                                      if v in levels else np.nan)
                true_level = labels.map(lambda v: levels.index(str(v))
                                        if str(v) in levels else np.nan)
                mask = pred_level.notna() & true_level.notna()
                mae = float((pred_level[mask] - true_level[mask]).abs().mean()) \
                    if mask.any() else None
                report[name] = {"type": qtype, "mae_level": mae,
                                "n": int(mask.sum())}
            else:   # noul
                p = pd.to_numeric(out["{}_p".format(name)], errors="coerce")
                y = pd.to_numeric(labels, errors="coerce")
                mask = p.notna() & y.notna()
                pv, yv = p[mask].values, (y[mask] >= 0.5).astype(float).values
                # AUC(无 sklearn 也算得动: 秩统计)
                auc = None
                if len(pv) > 1 and len(set(yv)) == 2:
                    order = np.argsort(pv)
                    ranks = np.empty_like(order, dtype=float)
                    ranks[order] = np.arange(1, len(pv) + 1)
                    n_pos, n_neg = yv.sum(), (1 - yv).sum()
                    auc = float((ranks[yv == 1].sum() -
                                 n_pos * (n_pos + 1) / 2) / (n_pos * n_neg))
                ece, bins = expected_calibration_error(pv, yv, self.n_bins)
                report[name] = {"type": qtype, "auc": round(auc, 4) if auc else None,
                                "ece": round(ece, 4), "bins": bins,
                                "n": int(mask.sum())}
        return report
