# -*- coding: utf-8 -*-
# TSJEPAClassification 验收 (v0.2.21): 时序 JEPA 分类（状态/异常检测）
# 场景: 正弦幅值异常段(1.6x) → 窗末标签 abnormal/normal
import os
import sys
sys.path.insert(0, "d:/datas/share/traes/easymlops-trae")

import numpy as np
import pandas as pd

PASS, FAIL = [], []
PKL = os.path.join(os.path.dirname(os.path.abspath(__file__)), "_tmp_tsc.pkl")


def check(name, cond, detail=""):
    if cond:
        PASS.append(name)
        print("[PASS] {} {}".format(name, detail))
    else:
        FAIL.append(name)
        print("[FAIL] {} {}".format(name, detail))


t = np.arange(400)
rng = np.random.RandomState(19)
value = 10 * np.sin(2 * np.pi * t / 24) + rng.normal(0, 0.3, 400)
anomaly_mask = (t > 200) & (t <= 260)
value2 = value.copy()
value2[anomaly_mask] *= 1.6   # 异常段幅值放大
ts_df = pd.DataFrame({"value": value2})
labels = pd.Series(np.where(anomaly_mask, "abnormal", "normal"),
                   index=ts_df.index)

from easymlops.ts.jepa import TSJEPAClassification

pipe = TSJEPAClassification(time_period=48, patch_len=16, d_model=32,
                            nhead=4, num_layers=2, pretrain_epochs=10,
                            epochs=200, lr=1e-2)
pipe.fit(ts_df, y=labels)

# 1. 预训练收敛
print("=== 1. pretrain convergence ===")
check("pretrain_loss_decreases", len(pipe.pretrain_losses_) > 0 and
      pipe.pretrain_losses_[-1] < pipe.pretrain_losses_[0],
      "{:.3f} -> {:.3f}".format(pipe.pretrain_losses_[0],
                                pipe.pretrain_losses_[-1]))
check("pretrain_no_nan", all(np.isfinite(pipe.pretrain_losses_)))

# 2. 异常窗预测（末窗末行落在异常段）
print("=== 2. abnormal window ===")
abnormal_out = pipe.transform(ts_df.iloc[:251].copy())   # 末行 251 = abnormal
check("abnormal_pred", abnormal_out.iloc[0]["label"] == "abnormal",
      "label={} conf={:.3f}".format(abnormal_out.iloc[0]["label"],
                                    abnormal_out.iloc[0]["confidence"]))
check("probs_sum1", 0 < abnormal_out.iloc[0]["confidence"] <= 1.0)

# 3. 正常窗预测（末窗末行在正常段）
print("=== 3. normal window ===")
normal_out = pipe.transform(ts_df.iloc[350:].copy())     # 末行 399 = normal
check("normal_pred", normal_out.iloc[0]["label"] == "normal",
      "label={} conf={:.3f}".format(normal_out.iloc[0]["label"],
                                    normal_out.iloc[0]["confidence"]))

# 3.5 semi-supervised two-step API
print("=== 3.5 semi-supervised two-step ===")
p_semi = TSJEPAClassification(time_period=48, patch_len=16, d_model=32,
                              nhead=4, num_layers=2, pretrain_epochs=10,
                              epochs=200, lr=1e-2)
p_semi.pretrain(ts_df[:300])
check("cls_semi_pretrain_state", p_semi._jepa_pretrained_state is not None)
p_semi.fit(ts_df[300:], y=labels[300:])
check("cls_semi_fit_reuses_state",
      p_semi.pretrain_losses_ == p_semi._jepa_pretrain_losses_)
semi_out = p_semi.transform(ts_df.iloc[330:500].copy())
check("cls_semi_works", semi_out.iloc[0]["label"] in ("abnormal", "normal"),
      "label={}".format(semi_out.iloc[0]["label"]))

# 4. save/load
print("=== 4. save/load ===")
pipe.save(PKL)
p2 = TSJEPAClassification(time_period=48)
p2.load(PKL)
out2 = p2.transform(ts_df.iloc[:251].copy())
check("save_load_consistent",
      out2.iloc[0]["label"] == abnormal_out.iloc[0]["label"])

if os.path.exists(PKL):
    os.remove(PKL)
print("")
print("================ SUMMARY ================")
print("PASS: {}, FAIL: {}".format(len(PASS), len(FAIL)))
if FAIL:
    print("FAILED:", FAIL)
    sys.exit(1)
print("ALL TESTS PASSED")
