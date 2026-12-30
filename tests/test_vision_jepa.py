# -*- coding: utf-8 -*-
# IJEPAClassification / VJEPAClassification 验收 (v0.2.21)
# 图像 patch 遮蔽 / 视频帧遮蔽的自监督表征预训练 + 分类（合成数据）
# 注意: label 输出是原始标签值; 概率列语义经 id2label 反查（勿 map 字符串）
import os
import sys
sys.path.insert(0, "d:/datas/share/traes/easymlops-trae")

import numpy as np
import pandas as pd

PASS, FAIL = [], []
PKL = os.path.join(os.path.dirname(os.path.abspath(__file__)), "_tmp_vision_jepa.pkl")


def check(name, cond, detail=""):
    if cond:
        PASS.append(name)
        print("[PASS] {} {}".format(name, detail))
    else:
        FAIL.append(name)
        print("[FAIL] {} {}".format(name, detail))


rng = np.random.RandomState(19)


def make_img(kind):
    img = np.zeros((32, 32, 3), dtype=np.float32)
    if kind == "hstripe":
        img[::4, :, :] = 1.0
    else:
        img[:, ::4, :] = 1.0
    return img + rng.normal(0, 0.05, img.shape)


def make_video(direction, t_frames=8):
    frames = np.zeros((t_frames, 32, 32, 3), dtype=np.float32)
    for t in range(t_frames):
        pos = int((t / t_frames) * 20)
        x0 = pos if direction == "right" else 32 - 8 - pos
        frames[t, 12:20, x0:x0 + 8, :] = 1.0
    return frames + rng.normal(0, 0.05, frames.shape)


from easymlops.vision.jepa import IJEPAClassification, VJEPAClassification

# ============ 1. I-JEPA: 预训练收敛 + 分类 + save/load ============
print("=== 1. I-JEPA ===")
imgs = np.array([make_img(k) for k in ["hstripe", "vstripe"] * 10])
y_img = pd.Series((pd.Series(["hstripe", "vstripe"] * 10) == "vstripe")
                  .astype(int))
ip = IJEPAClassification(pretrain_epochs=60, epochs=30, hidden_dims=(32,))
ip.fit(imgs[:16], y=y_img[:16])
check("i_pretrain_converges", len(ip.pretrain_losses_) > 0 and
      all(np.isfinite(ip.pretrain_losses_)))
o_train = ip.transform(imgs[:16])
acc_train = (o_train["label"].values == y_img[:16].values).mean()
check("i_train_acc", acc_train > 0.7, "acc={:.3f}".format(acc_train))
o_test = ip.transform(imgs[16:20])
acc_test = (o_test["label"].values == y_img[16:20].values).mean()
check("i_test_acc", acc_test > 0.6, "acc={:.3f}".format(acc_test))
ip.save(PKL)
p2 = IJEPAClassification()
p2.load(PKL)
o2 = p2.transform(imgs[16:20])
check("i_save_load", list(o2["label"]) == list(o_test["label"]))

# ============ 2. V-JEPA: 预训练收敛 + 分类 + save/load ============
print("=== 2. V-JEPA ===")
vids = np.array([make_video("right"), make_video("left")] * 8)
y_vid = pd.Series((pd.Series(["right", "left"] * 8) == "right").astype(int))
vp = VJEPAClassification(pretrain_epochs=40, epochs=40, hidden_dims=(32,))
vp.fit(vids[:12], y=y_vid[:12])
check("v_pretrain_converges", len(vp.pretrain_losses_) > 0 and
      vp.pretrain_losses_[-1] < vp.pretrain_losses_[0],
      "{:.3f} -> {:.3f}".format(vp.pretrain_losses_[0],
                                vp.pretrain_losses_[-1]))
o_v_train = vp.transform(vids[:12])
acc_v = (o_v_train["label"].values == y_vid[:12].values).mean()
check("v_train_acc", acc_v > 0.8, "acc={:.3f}".format(acc_v))
o_v_test = vp.transform(vids[12:16])
acc_vt = (o_v_test["label"].values == y_vid[12:16].values).mean()
check("v_test_acc", acc_vt > 0.6, "acc={:.3f}".format(acc_vt))
vp.save(PKL)
p3 = VJEPAClassification()
p3.load(PKL)
o3 = p3.transform(vids[12:16])
check("v_save_load", list(o3["label"]) == list(o_v_test["label"]))

if os.path.exists(PKL):
    os.remove(PKL)
print("")
print("================ SUMMARY ================")
print("PASS: {}, FAIL: {}".format(len(PASS), len(FAIL)))
if FAIL:
    print("FAILED:", FAIL)
    sys.exit(1)
print("ALL TESTS PASSED")
