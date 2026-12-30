# -*- coding: utf-8 -*-
# XGB/CatBoost 四件套验收 (v0.2.21): 分类/回归 + 三引擎 stacking + save/load
import os
import sys
sys.path.insert(0, "d:/datas/share/traes/easymlops-trae")

import numpy as np
import pandas as pd
from sklearn.datasets import make_classification, make_regression
from sklearn.metrics import roc_auc_score, mean_squared_error

PASS, FAIL = [], []
PKL = os.path.join(os.path.dirname(os.path.abspath(__file__)), "_tmp_xgbcat.pkl")


def check(name, cond, detail=""):
    if cond:
        PASS.append(name)
        print("[PASS] {} {}".format(name, detail))
    else:
        FAIL.append(name)
        print("[FAIL] {} {}".format(name, detail))


x_c, y_c = make_classification(n_samples=400, n_features=5, n_informative=3,
                               n_classes=2, random_state=13)
clf_df = pd.DataFrame(x_c, columns=["f{}".format(i) for i in range(5)])
y_c = pd.Series(y_c)
train_c, test_c = clf_df[:320].copy(), clf_df[320:].copy()
y_train_c, y_test_c = y_c[:320], y_c[320:]

x_r, y_r = make_regression(n_samples=400, n_features=5, noise=12.0, random_state=13)
reg_df = pd.DataFrame(x_r, columns=["g{}".format(i) for i in range(5)])
y_r = pd.Series(y_r)
train_r, test_r = reg_df[:320].copy(), reg_df[320:].copy()

from easymlops.table.classification import XGBClassification, CatBoostClassification
from easymlops.table.regression import XGBRegression, CatBoostRegression

# ============ 1. XGB/CatBoost 分类 ============
print("=== 1. classification ===")
xgbc = XGBClassification(y=y_train_c, native_init_params={"n_estimators": 60})
xgbc.fit(train_c)
xout = xgbc.transform(test_c.copy())
prob_cols = [c for c in xout.columns if c not in test_c.columns]
check("xgb_clf_cols", len(prob_cols) == 2 and
      np.allclose(xout[prob_cols].sum(axis=1), 1.0, atol=1e-5))
auc_xgb = roc_auc_score(y_test_c, xout[[c for c in prob_cols if int(c) == 1][0]].astype(float))
check("xgb_clf_auc", auc_xgb > 0.7, "auc={:.3f}".format(auc_xgb))

catc = CatBoostClassification(y=y_train_c, native_init_params={"iterations": 80})
catc.fit(train_c)
cout = catc.transform(test_c.copy())
cprob_cols = [c for c in cout.columns if c not in test_c.columns]
auc_cat = roc_auc_score(y_test_c, cout[[c for c in cprob_cols if int(c) == 1][0]].astype(float))
check("cat_clf_auc", auc_cat > 0.7, "auc={:.3f}".format(auc_cat))

s_x = xgbc.transform_single({"f0": 1.0, "f1": 1.0, "f2": 1.0, "f3": 1.0,
                             "f4": 1.0})
check("xgb_clf_single", len(s_x) == 2 and
      abs(sum(s_x.values()) - 1.0) < 1e-3)

# save/load
xgbc.save(PKL)
xgbc2 = XGBClassification(y=y_train_c)
xgbc2.load(PKL)
out2 = xgbc2.transform(test_c.copy())
check("xgb_clf_save_load", np.allclose(xout[prob_cols].values,
                                       out2[prob_cols].values, atol=1e-6))

# ============ 2. XGB/CatBoost 回归 ============
print("=== 2. regression ===")
xgbr = XGBRegression(y=y_r[:320], native_init_params={"n_estimators": 80})
xgbr.fit(train_r)
xr = xgbr.transform(test_r.copy())
rmse_xgb = mean_squared_error(y_r[320:], xr["pred"].astype(float)) ** 0.5
check("xgb_reg_rmse", np.isfinite(rmse_xgb), "rmse={:.2f}".format(rmse_xgb))

catr = CatBoostRegression(y=y_r[:320], native_init_params={"iterations": 100})
catr.fit(train_r)
cr = catr.transform(test_r.copy())
rmse_cat = mean_squared_error(y_r[320:], cr["pred"].astype(float)) ** 0.5
check("cat_reg_rmse", np.isfinite(rmse_cat) and rmse_cat < 50,
      "rmse={:.2f}".format(rmse_cat))

# ============ 3. 三引擎 stacking ============
print("=== 3. three-engine stacking ===")
from easymlops.table.classification import LGBMClassification
from easymlops.table.ensemble import StackingClassification

stack = StackingClassification(
    base_pipes=[LGBMClassification(y=y_train_c, use_faster_predictor=False),
                XGBClassification(y=y_train_c,
                                  native_init_params={"n_estimators": 50}),
                CatBoostClassification(y=y_train_c,
                                       native_init_params={"iterations": 60})],
    meta_pipe=LGBMClassification(y=y_train_c, use_faster_predictor=False),
    cv=3, random_state=42)
stack.fit(train_c)
sout = stack.transform(test_c.copy())
sprob = [c for c in sout.columns if str(c) == "1"][0]
auc_stack3 = roc_auc_score(y_test_c, sout[sprob].astype(float))
check("stack3_auc", auc_stack3 > 0.7, "auc={:.3f}".format(auc_stack3))

if os.path.exists(PKL):
    os.remove(PKL)
print("")
print("================ SUMMARY ================")
print("PASS: {}, FAIL: {}".format(len(PASS), len(FAIL)))
if FAIL:
    print("FAILED:", FAIL)
    sys.exit(1)
print("ALL TESTS PASSED")
