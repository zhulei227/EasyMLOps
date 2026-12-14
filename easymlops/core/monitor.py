# -*- coding: utf-8 -*-
"""
线上漂移监控（v0.2.21 新增）：组合已有组件形成闭环——

    训练期参考数据 + 线上数据(LocalStorage/ES/DataFrame)
        → AdversarialValidationPipe(整体分布 shift_auc)
        → 列级漂移(std 归一, 复用 audit_leakage 逻辑)
        → [可选] 决策/分类模型质量门禁(DecisionModelEvaluator/准确率)
        → Tracker(swanlab) 记录 + 告警回调

不引入新依赖；漂移判定阈值均可配置。

Example:
    >>> from easymlops.core.monitor import DriftMonitor
    >>> monitor = DriftMonitor(reference_df=train_df, tracker=Tracker(mode="offline"))
    >>> report = monitor.check(current_df)          # 定时/手动触发
    >>> print(report["passed"], report["shift_auc"], report["drifted_cols"])
    >>> monitor.watch(current_df)                   # 记录到 tracker 并触发告警
"""

import numpy as np
import pandas as pd

from easymlops.table.validation import audit_leakage

__all__ = ["DriftMonitor"]


class DriftMonitor(object):
    """线上漂移监控器（详见模块 docstring）。

    Args:
        reference_df: 训练期特征快照（DataFrame）
        tracker: easymlops.core.tracker.Tracker 实例；None 不记录
        alert_callback: callable(report) -> None，passed=False 时触发；None 跳过
        shift_auc_max: 整体分布偏移告警阈值（shift_auc > 该值判定漂移）
        drift_std_ratio: 列级漂移阈值（|mean 差| > ratio * 参考列 std）
        min_rows: 最小样本量，低于该值跳过 adv 检查（仅做列级）
        random_state: 内部判别器随机种子
    """

    def __init__(self, reference_df, tracker=None, alert_callback=None,
                 shift_auc_max=0.7, drift_std_ratio=0.5, min_rows=100,
                 random_state=42):
        self.reference_df = reference_df.reset_index(drop=True)
        self.tracker = tracker
        self.alert_callback = alert_callback
        self.shift_auc_max = float(shift_auc_max)
        self.drift_std_ratio = float(drift_std_ratio)
        self.min_rows = int(min_rows)
        self.random_state = int(random_state)
        self.history_ = []   # 每次 check 的 report 追加(内存态)

    def _column_drift(self, current_df):
        """数值列 std 归一漂移：|mean 差| > ratio * ref_std。"""
        drifted = {}
        common = [c for c in self.reference_df.columns
                  if c in current_df.columns and
                  np.issubdtype(self.reference_df[c].dtype, np.number) and
                  np.issubdtype(current_df[c].dtype, np.number)]
        for c in common:
            try:
                ref_m = float(self.reference_df[c].astype(float).mean())
                ref_s = float(self.reference_df[c].astype(float).std()) or 1e-9
                cur_m = float(current_df[c].astype(float).mean())
            except Exception:
                continue
            ratio = abs(cur_m - ref_m) / max(ref_s, 1e-9)
            if ratio > self.drift_std_ratio:
                drifted[c] = {"ref_mean": round(ref_m, 4),
                              "cur_mean": round(cur_m, 4),
                              "drift_ratio": round(ratio, 4)}
        return drifted

    def check(self, current_df, y_true=None, pipe=None):
        """执行一次漂移检查，返回 report dict。

        Args:
            current_df: 线上数据（DataFrame）
            y_true: 线上真实标签；提供且 pipe 提供时做质量门禁（准确率）
            pipe: 已 fit 的分类 pipe（输出含概率列）；与 y_true 配合使用
        """
        current_df = pd.DataFrame(current_df).reset_index(drop=True)
        report = {"passed": True, "shift_auc": None, "drifted_cols": {},
                  "quality_gate": None, "warnings": [], "n_rows": len(current_df)}

        # 1. 整体分布偏移（对抗验证）
        if len(current_df) >= self.min_rows:
            try:
                from easymlops.table.ensemble import AdversarialValidationPipe
                adv = AdversarialValidationPipe(test_df=current_df,
                                                random_state=self.random_state)
                adv.fit(self.reference_df)
                report["shift_auc"] = adv.shift_auc_
                if report["shift_auc"] is not None and \
                        report["shift_auc"] > self.shift_auc_max:
                    report["passed"] = False
                    report["warnings"].append(
                        "distribution shift: shift_auc={:.3f} > {}".format(
                            report["shift_auc"], self.shift_auc_max))
            except Exception as exc:
                report["warnings"].append("adv check skipped: {}".format(str(exc)[:120]))

        # 2. 列级漂移
        drifted = self._column_drift(current_df)
        if drifted:
            report["drifted_cols"] = drifted
            report["passed"] = False
            report["warnings"].append(
                "column drift: {} (threshold {:.2f} std)".format(
                    ",".join(drifted), self.drift_std_ratio))

        # 3. 质量门禁（可选）
        if y_true is not None and pipe is not None:
            try:
                probs = pipe.transform(current_df.copy())
                prob_cols = [c for c in probs.columns if c not in current_df.columns]
                prob_col = prob_cols[-1]
                pred = (pd.to_numeric(probs[prob_col], errors="coerce") >= 0.5).astype(int)
                acc = float((pd.Series(pred).astype(int).values ==
                             np.asarray(y_true).astype(int)).mean())
                report["quality_gate"] = {"accuracy": round(acc, 4)}
                if acc < 0.5:
                    report["passed"] = False
                    report["warnings"].append(
                        "quality gate failed: online accuracy={:.3f}".format(acc))
            except Exception as exc:
                report["warnings"].append("quality gate skipped: {}".format(str(exc)[:120]))

        self.history_.append(report)
        return report

    def watch(self, current_df, y_true=None, pipe=None):
        """check + tracker 记录 + 告警回调。"""
        report = self.check(current_df, y_true=y_true, pipe=pipe)
        if self.tracker is not None:
            metrics = {"drift_passed": 1.0 if report["passed"] else 0.0,
                       "drift_col_count": float(len(report["drifted_cols"]))}
            if report["shift_auc"] is not None:
                metrics["drift_shift_auc"] = float(report["shift_auc"])
            if report["quality_gate"] is not None:
                metrics["drift_online_acc"] = report["quality_gate"]["accuracy"]
            self.tracker.log(metrics)
        if not report["passed"] and self.alert_callback is not None:
            self.alert_callback(report)
        return report
