# -*- coding: utf-8 -*-
# 第四波 pipe 验收 (v0.2.17): AdversarialValidationPipe / MultiSeedAveragingPipe /
# PolynomialInteractionPipe / ThresholdOptimization
import os
import sys
sys.path.insert(0, "d:/datas/share/traes/easymlops-trae")

import numpy as np
import pandas as pd
from sklearn.datasets import make_classification, make_regression

from easymlops.table.ensemble import AdversarialValidationPipe, MultiSeedAveragingPipe
from easymlops.table.features import PolynomialInteractionPipe
from easymlops.table.postprocess import ThresholdOptimization

PASS, FAIL = [], []
PKL = os.path.join(os.path.dirname(os.path.abspath(__file__)), "_tmp_wave4.pkl")


def check(name, cond, detail=""):
    if cond:
        PASS.append(name)
        print("[PASS] {} {}".format(name, detail))
    else:
        FAIL.append(name)
        print("[FAIL] {} {}".format(name, detail))


rng = np.random.RandomState(3)

# ============ 1. PolynomialInteractionPipe ============
print("=== 1. PolynomialInteractionPipe ===")
df_p = pd.DataFrame({"amount": [10.0, 20.0, 30.0], "price": [2.0, 4.0, 5.0],
                     "qty": [1, 2, 3]})
ppipe = PolynomialInteractionPipe(cols=["amount", "price", "qty"])
pout = ppipe.fit(df_p.copy()).transform(df_p.copy())
check("poly_cols", "amount_x_price" in pout.columns and
      "amount_x_qty" in pout.columns and "price_x_qty" in pout.columns)
check("poly_values", abs(pout["amount_x_price"].iloc[1] - 80.0) < 1e-9)
ppipe.save(PKL)
ppipe2 = PolynomialInteractionPipe(cols=["amount", "price"])
ppipe2.load(PKL)
check("poly_save_load", abs(ppipe2.transform(df_p.copy())
                            ["price_x_qty"].iloc[2] - 15.0) < 1e-9)
single_p = ppipe.transform_single({"amount": 10.0, "price": 3.0, "qty": 2})
check("poly_single", abs(single_p["amount_x_price"] - 30.0) < 1e-9)

# ============ 2. ThresholdOptimization ============
print("=== 2. ThresholdOptimization ===")
n_t = 400
y_t = pd.Series(rng.binomial(1, 0.4, n_t))
# 构造偏移概率: 真实 P(y=1|x) 集中在 0.35 附近 → F1 最优阈值应低于 0.5
probs = np.clip(y_t * 0.35 + rng.normal(0.18, 0.08, n_t), 0.01, 0.99)
prob_df = pd.DataFrame({"pred": probs})
tpipe = ThresholdOptimization(col="pred", y=y_t)
tpipe.fit(prob_df)
check("thresh_fitted", tpipe.best_threshold_ < 0.5 and
      tpipe.best_score_ is not None,
      "t={:.2f} f1={:.3f}".format(tpipe.best_threshold_, tpipe.best_score_))
tout = tpipe.transform(prob_df.copy())
check("thresh_binarized", set(tout["pred"].unique()).issubset({0.0, 1.0}))
from sklearn.metrics import f1_score
f1_05 = f1_score(y_t, (probs > 0.5).astype(float))
f1_opt = f1_score(y_t, (probs > tpipe.best_threshold_).astype(float))
check("thresh_beats_default", f1_opt >= f1_05,
      "opt={:.3f} vs 0.5={:.3f}".format(f1_opt, f1_05))
tpipe.save(PKL)
tpipe2 = ThresholdOptimization(col="pred")
tpipe2.load(PKL)
check("thresh_save_load", abs(tpipe2.best_threshold_ - tpipe.best_threshold_) < 1e-9)
s_t = tpipe.transform_single({"pred": 0.6})
check("thresh_single", s_t["pred"] in (0.0, 1.0))

# ============ 3. AdversarialValidationPipe ============
print("=== 3. AdversarialValidationPipe ===")
x_tr, y_tr = make_regression(n_samples=300, n_features=5, random_state=3)
train_adv = pd.DataFrame(x_tr, columns=["f{}".format(i) for i in range(5)])
# 测试分布: 每列平移 + 噪声放大 → 应检出显著偏移
x_te = x_tr + 2.0 + rng.normal(0, 3, x_tr.shape)
test_adv = pd.DataFrame(x_te, columns=["f{}".format(i) for i in range(5)])
apipe = AdversarialValidationPipe(y=pd.Series(y_tr), test_df=test_adv,
                                  random_state=3)
apipe.fit(train_adv)
check("adv_shift_detected", apipe.shift_auc_ is not None and
      apipe.shift_auc_ > 0.7, "shift_auc={:.3f}".format(apipe.shift_auc_ or 0.0))
aout = apipe.transform(test_adv.copy())
check("adv_prob_column", "adv_prob" in aout.columns and
      aout["adv_prob"].between(0, 1).all() and
      (aout["adv_prob"] < 0.5).mean() > 0.7,
      "low_prob_ratio={:.2f}".format((aout["adv_prob"] < 0.5).mean()))
apipe.save(PKL)
apipe2 = AdversarialValidationPipe()
apipe2.load(PKL)
check("adv_save_load", abs((apipe2.shift_auc_ or 0) - (apipe.shift_auc_ or 0)) < 1e-9)
s_a = apipe.transform_single({"f0": 1.0, "f1": 1.0, "f2": 1.0, "f3": 1.0,
                              "f4": 1.0})
check("adv_single", 0.0 <= s_a["adv_prob"] <= 1.0)

# ============ 4. MultiSeedAveragingPipe ============
print("=== 4. MultiSeedAveragingPipe ===")
from easymlops.table.regression import LGBMRegression
x_r, y_r = make_regression(n_samples=300, n_features=5, noise=20.0, random_state=3)
reg_df = pd.DataFrame(x_r, columns=["f{}".format(i) for i in range(5)])
y_r = pd.Series(y_r)
train_r, test_r = reg_df[:240].copy(), reg_df[240:].copy()
mpipe = MultiSeedAveragingPipe(
    base_pipe=LGBMRegression(y=y_r[:240], use_faster_predictor=False),
    seeds=[0, 1, 2])
mpipe.fit(train_r)
mout = mpipe.transform(test_r.copy())
pred_col = mout.columns[0]
check("multi_seed_transform", len(mout) == len(test_r) and
      np.isfinite(mout[pred_col].astype(float)).all())
# 与单种子对比: 平均后的 rmse 不劣于单种子最差表现
single = LGBMRegression(y=y_r[:240], use_faster_predictor=False)
single.fit(train_r)
s_out = single.transform(test_r.copy())[pred_col].astype(float)
from sklearn.metrics import mean_squared_error
rmse_avg = mean_squared_error(y_r[240:], mout[pred_col].astype(float)) ** 0.5
rmse_single = mean_squared_error(y_r[240:], s_out) ** 0.5
check("multi_seed_reasonable", rmse_avg < rmse_single * 1.2,
      "avg={:.2f} single={:.2f}".format(rmse_avg, rmse_single))
mpipe.save(PKL)
mpipe2 = MultiSeedAveragingPipe()
mpipe2.load(PKL)
check("multi_seed_save_load", np.allclose(
    mout[pred_col].astype(float).to_numpy(),
    mpipe2.transform(test_r.copy())[pred_col].astype(float).to_numpy(), atol=1e-9))

if os.path.exists(PKL):
    os.remove(PKL)
print("")
print("================ SUMMARY ================")
print("PASS: {}, FAIL: {}".format(len(PASS), len(FAIL)))
if FAIL:
    print("FAILED:", FAIL)
    sys.exit(1)
print("ALL TESTS PASSED")
