# -*- coding: utf-8 -*-
# LLM/决策模型验收 (v0.2.12): DecisionModelPipe(mock laya + mock service) /
# LoRAFineTuner(tiny 因果 LM 真实 LoRA 训练, CPU)
import json
import os
import sys
import threading
import time
sys.path.insert(0, "d:/datas/share/traes/easymlops-trae")

import numpy as np
import pandas as pd
from http.server import BaseHTTPRequestHandler, HTTPServer

from easymlops.llm import DecisionModelPipe, LoRAFineTuner
from easymlops import TablePipeLine

PASS, FAIL = [], []
PKL = os.path.join(os.path.dirname(os.path.abspath(__file__)), "_tmp_llm.pkl")

QUESTIONS = [
    {"name": "intent", "type": "choice", "instructions": "用户意图",
     "criteria": {"refund": "退款", "logistics": "物流", "other": "其他"}},
    {"name": "urgency", "type": "score", "instructions": "紧急程度",
     "criteria": ["lvl0", "lvl1", "lvl2"]},
    {"name": "is_angry", "type": "noul", "instructions": "是否愤怒语气"},
]


def make_mock_payload(state):
    return {
        "answers": {
            "intent": {"choice": "refund"},
            "urgency": {"choice": "lvl1"},
            "is_angry": {"p": 0.87},
        },
        "probabilities": {
            "intent": {"refund": 0.72, "logistics": 0.18, "other": 0.10},
            "urgency": {"lvl0": 0.15, "lvl1": 0.60, "lvl2": 0.25},
            "is_angry": 0.87,
        },
        "confidence": 0.72,
    }


class MockDecisionEngine(object):
    """mock laya Router: 相同 predict 契约(支持任意 questions)"""
    def predict(self, state, questions, **kwargs):
        assert isinstance(questions, dict) and questions
        answers, probabilities = {}, {}
        for name, qdef in questions.items():
            if qdef["type"] == "choice":
                options = list(qdef["criteria"].keys())
                hit = options[0]
                rest = 0.1 / max(1, len(options) - 1)
                answers[name] = {"choice": hit}
                probabilities[name] = {o: (0.9 if o == hit else rest) for o in options}
            elif qdef["type"] == "score":
                levels = list(qdef["criteria"])
                hit = levels[min(1, len(levels) - 1)]
                rest = 0.4 / max(1, len(levels) - 1)
                answers[name] = {"choice": hit}
                probabilities[name] = {l: (0.6 if l == hit else rest) for l in levels}
            else:
                answers[name] = {"p": 0.87}
                probabilities[name] = 0.87
        return {"answers": answers, "probabilities": probabilities, "confidence": 0.87}


def check(name, cond, detail=""):
    if cond:
        PASS.append(name)
        print("[PASS] {} {}".format(name, detail))
    else:
        FAIL.append(name)
        print("[FAIL] {} {}".format(name, detail))


df = pd.DataFrame({
    "text": ["我要退款", "物流太慢了", "你们服务真差", "查询订单"],
    "city": ["bj", "sh", "bj", "sz"],
})


# ============ 1. DecisionModelPipe: 本地后端(mock 引擎注入) ============
print("=== 1. decision pipe local backend (mock engine) ===")
pipe = DecisionModelPipe(questions=QUESTIONS, backend="laya", state_col="text")
pipe.fit(df)                     # 框架 fit(记录列名; laya Router 轻量构建)
pipe._engine = MockDecisionEngine()
out = pipe.transform(df.copy())
expected_cols = {"state", "intent_pred", "intent_refund", "intent_logistics", "intent_other",
                 "urgency_pred", "urgency_level", "urgency_lvl0", "urgency_lvl1",
                 "urgency_lvl2", "is_angry_p"}
check("decision_output_contract", expected_cols.issubset(set(out.columns)),
      "cols={}".format(sorted(c for c in out.columns if c != "state")[:6]))
check("decision_choice_pred", (out["intent_pred"] == "refund").all())
probs_sum = out[["intent_refund", "intent_logistics", "intent_other"]].sum(axis=1)
check("decision_choice_probs", np.allclose(probs_sum, 1.0, atol=1e-6) and
      (out["intent_refund"] >= out[["intent_logistics", "intent_other"]].max(axis=1)).all())
check("decision_score", (out["urgency_pred"] == "lvl1").all() and
      (out["urgency_level"] == 1).all() and np.allclose(out["urgency_lvl1"], 0.60))
check("decision_noul", np.allclose(out["is_angry_p"], 0.87))

# save/load: 配置持久化 + 引擎重建(mock 重新注入)
pipe.save(PKL)
pipe2 = DecisionModelPipe(questions=QUESTIONS)
pipe2.load(PKL)
check("decision_save_load_config", pipe2.backend == "laya" and
      len(pipe2.questions) == 3)
pipe2._engine = MockDecisionEngine()
out2 = pipe2.transform(df.copy())
check("decision_save_load_output", out2["intent_pred"].equals(out["intent_pred"]))

# 单条推理
s = pipe.transform_single({"text": "我要退款"})
check("decision_single", s["intent_pred"] == "refund" and
      abs(s["is_angry_p"] - 0.87) < 1e-9)

# Pipeline 集成
pipeline = TablePipeLine()
pipeline.pipe(DecisionModelPipe(questions=QUESTIONS, backend="laya", state_col="text"))
pipeline.fit(df)
pipeline.models[-1]._engine = MockDecisionEngine()
pout = pipeline.transform(df.copy())
check("decision_pipeline", expected_cols.issubset(set(pout.columns)))

# ============ 2. service 后端(mock OpenAI/Jev 兼容服务) ============
print("=== 2. decision pipe service backend ===")
class _MockSystemOneServer(BaseHTTPRequestHandler):
    def do_POST(self):
        assert self.path == "/v1/systemone"
        body = json.loads(self.rfile.read(int(self.headers["Content-Length"])).decode("utf-8"))
        assert "state" in body and "intent" in body["questions"]
        resp = make_mock_payload(body["state"])
        self.send_response(200)
        self.send_header("Content-Type", "application/json")
        self.end_headers()
        self.wfile.write(json.dumps(resp).encode("utf-8"))

    def log_message(self, *args):
        pass

server = HTTPServer(("127.0.0.1", 0), _MockSystemOneServer)
port = server.server_address[1]
threading.Thread(target=server.serve_forever, daemon=True).start()
spipe = DecisionModelPipe(questions=QUESTIONS, backend="service",
                          api_base="http://127.0.0.1:{}".format(port),
                          api_key="test-key", state_col="text")
spipe.fit(df)
sout = spipe.transform(df.copy())
check("service_backend", (sout["intent_pred"] == "refund").all() and
      np.allclose(sout["intent_refund"], 0.72))
ss = spipe.transform_single({"text": "查询"})
check("service_single", ss["urgency_pred"] == "lvl1")
server.shutdown()


# ============ 3. LoRAFineTuner: auto_adapt + tiny 因果 LM 真实 LoRA 训练(CPU) ============
print("=== 3. LoRAFineTuner ===")
try:
    import torch
    import transformers
    import peft
    HAS_FT_DEPS = True
except ImportError:
    HAS_FT_DEPS = False

if HAS_FT_DEPS:
    from transformers import AutoConfig, AutoModelForCausalLM, AutoTokenizer
    TINY_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "_tiny_lm")
    if not os.path.isdir(TINY_DIR):
        from transformers import GPT2Config, GPT2LMHeadModel
        cfg = GPT2Config(vocab_size=256, n_positions=64, n_embd=32, n_layer=2, n_head=2)
        tiny = GPT2LMHeadModel(cfg)
        tok = AutoTokenizer.from_pretrained("gpt2") if False else None
        tiny.save_pretrained(TINY_DIR)
        # 保存一个极简 tokenizer(手写字表)
        vocab = {"<|endoftext|>": 0}
        for i in range(33, 127):
            vocab[chr(i)] = i - 32
        tok_dir = os.path.join(TINY_DIR, "tokenizer.json")
        with open(os.path.join(TINY_DIR, "vocab.json"), "w", encoding="utf-8") as f:
            json.dump(vocab, f)
        with open(os.path.join(TINY_DIR, "merges.txt"), "w", encoding="utf-8") as f:
            f.write("#version: 0.2\n")

    tuner = LoRAFineTuner("tiny-lm", local_path=TINY_DIR, lora_rank=4, lora_alpha=8,
                          device="cpu")
    info = tuner.auto_adapt()
    check("ft_auto_adapt", info["model_type"] == "gpt2" and
          any("c_attn" in t or "proj" in t for t in info["target_modules"]) and
          info["model_class"] == "AutoModelForCausalLM",
          "targets={}".format(info["target_modules"][:5]))

    samples = [
        {"prompt": "route: refund request\n", "completion": "answer: refund\n"},
        {"prompt": "route: slow delivery\n", "completion": "answer: logistics\n"},
        {"prompt": "route: where is my order\n", "completion": "answer: logistics\n"},
        {"prompt": "route: angry complaint\n", "completion": "answer: other\n"},
    ]
    OUT_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "_lora_out")
    result = tuner.train_sft(samples, output_dir=OUT_DIR, epochs=1, lr=5e-4, batch_size=2)
    check("ft_train_sft", result["steps"] >= 2 and
          os.path.exists(os.path.join(OUT_DIR, "adapter_config.json")))
    # load_adapter 后可推理
    model = tuner.load_adapter(OUT_DIR)
    check("ft_load_adapter", model is not None)
    # merge_and_export
    merged_dir = os.path.join(os.path.dirname(os.path.abspath(__file__)), "_lora_merged")
    tuner.merge_and_export(merged_dir)
    check("ft_merge_export", os.path.exists(os.path.join(merged_dir, "config.json")))
    # 清理
    import shutil
    shutil.rmtree(OUT_DIR, ignore_errors=True)
    shutil.rmtree(merged_dir, ignore_errors=True)
else:
    print("[SKIP] transformers/peft not installed")

# ============ 4. 真实 laya 冒烟(可选: 需下载 322M checkpoint) ============
print("=== 4. real laya smoke (optional) ===")
try:
    import laya as _laya
    HAS_LAYA = True
except ImportError:
    HAS_LAYA = False

if HAS_LAYA and os.environ.get("EASYMLOPS_TEST_REAL_LAYA") == "1":
    rpipe = DecisionModelPipe(questions=QUESTIONS, backend="laya", state_col="text")
    rpipe.fit(df)
    rout = rpipe.transform(df.iloc[:2].copy())
    check("real_laya_smoke", "intent_pred" in rout.columns and
          rout["intent_pred"].notna().all())
else:
    print("[SKIP] real laya smoke: set EASYMLOPS_TEST_REAL_LAYA=1 to enable "
          "(downloads 322M checkpoint)")

# ============ 5. DecisionSampleGenerator(微调样本生成) ============
print("=== 5. DecisionSampleGenerator ===")
from easymlops.llm import DecisionSampleGenerator

sgen_df = pd.DataFrame({
    "text": ["refund now", "slow shipping", "angry!", "where order", "refund pls"],
    "label": ["refund", "logistics", "other", "logistics", "refund"],
    "urgent": [1, 0, 1, 0, 0],
})
sgen = DecisionSampleGenerator(
    questions=[{"name": "intent", "type": "choice", "instructions": "用户意图"},
               {"name": "is_urgent", "type": "noul", "instructions": "是否紧急"}],
    text_col="text", random_state=42)
samples = sgen.generate(sgen_df, label_map={"intent": "label", "is_urgent": "urgent"})
check("sgen_count", len(samples) == len(sgen_df) and sgen.last_skipped_ == 0)
s0 = samples[0]
check("sgen_contract", set(s0.keys()) == {"state", "questions", "answers"} and
      s0["answers"]["intent"]["choice"] in ("refund", "logistics", "other") and
      s0["answers"]["is_urgent"]["p"] in (0.0, 1.0))
check("sgen_criteria_from_data", set(s0["questions"]["intent"]["criteria"].keys()) ==
      {"refund", "logistics", "other"})
# 非法标签行跳过
sgen_df2 = pd.DataFrame({"text": ["ok", "bad"], "label": ["refund", "unknown_label"]})
sgen2 = DecisionSampleGenerator(
    questions=[{"name": "intent", "type": "choice",
                "criteria": {"refund": "refund request"}}],
    text_col="text")
samples2 = sgen2.generate(sgen_df2, label_map={"intent": "label"})
check("sgen_skips_invalid", len(samples2) == 1 and sgen2.last_skipped_ == 1)
# split 可复现
train_s, val_s = sgen.split(samples, val_ratio=0.2)
train_s2, val_s2 = sgen.split(samples, val_ratio=0.2)
check("sgen_split", len(val_s) >= 1 and len(train_s) + len(val_s) == len(samples) and
      train_s == train_s2 and val_s == val_s2)

# ============ 6. DecisionModelServer(Jev 兼容服务化 + 客户端对偶) ============
print("=== 6. DecisionModelServer ===")
try:
    import fastapi
    import httpx
    HAS_SERVE = True
except ImportError:
    HAS_SERVE = False

if HAS_SERVE:
    from easymlops.llm import DecisionModelServer
    from fastapi.testclient import TestClient

    spipe3 = DecisionModelPipe(questions=QUESTIONS, backend="laya", state_col="text")
    spipe3.fit(df)
    spipe3._engine = MockDecisionEngine()
    dserver = DecisionModelServer(spipe3)
    app = dserver.build_app()
    # 线程内 uvicorn 真实服务(TestClient 与本环境 starlette/httpx 版本不兼容)
    import uvicorn
    import httpx

    uconfig = uvicorn.Config(app, host="127.0.0.1", port=0, log_level="error")
    userver = uvicorn.Server(uconfig)
    uthread = threading.Thread(target=userver.run, daemon=True)
    uthread.start()
    for _ in range(50):
        if userver.started:
            break
        time.sleep(0.1)
    hport = userver.servers[0].sockets[0].getsockname()[1]
    http = httpx.Client(base_url="http://127.0.0.1:{}".format(hport))

    r = http.get("/health")
    check("serve_health", r.status_code == 200 and
          r.json()["questions"] == ["intent", "urgency", "is_angry"])
    r = http.post("/v1/systemone", json={"state": "我要退款"})
    body = r.json()
    check("serve_default_questions", r.status_code == 200 and
          body["answers"]["intent"]["choice"] == "refund" and "state" in body)
    dyn_q = {"lang": {"type": "choice", "instructions": "language",
                      "criteria": {"zh": "chinese", "en": "english"}}}
    r = http.post("/v1/systemone", json={"state": "x", "questions": dyn_q})
    check("serve_dynamic_questions", r.status_code == 200 and
          "lang" in r.json()["answers"])

    # 客户端对偶: service 后端 pipe 指向本服务(同一 HTTP 服务)
    cpipe2 = DecisionModelPipe(questions=QUESTIONS, backend="service",
                               api_base="http://127.0.0.1:{}".format(hport),
                               state_col="text")
    cpipe2.fit(df)
    rout2 = cpipe2.transform(df.copy())
    probs_sum2 = rout2[["intent_refund", "intent_logistics", "intent_other"]].sum(axis=1)
    check("serve_client_duality", (rout2["intent_pred"] == "refund").all() and
          np.allclose(probs_sum2, 1.0, atol=1e-6) and
          rout2["is_angry_p"].between(0, 1).all())
    userver.should_exit = True
    uthread.join(timeout=5)
else:
    print("[SKIP] fastapi/httpx not installed")

if os.path.exists(PKL):
    os.remove(PKL)
print("")

# ============ 7. DecisionModelEvaluator + TemperatureCalibrator ============
print("=== 7. evaluator + temperature calibration ===")
from easymlops.llm import DecisionModelEvaluator, TemperatureCalibrator
from easymlops.llm.eval import expected_calibration_error

rng_e = np.random.RandomState(11)
n_e = 400
overconfident = pd.DataFrame({
    "intent_pred": ["refund"] * n_e,
    "intent_refund": [0.95] * n_e,
    "intent_logistics": [0.03] * n_e,
    "intent_other": [0.02] * n_e,
    "is_angry_p": rng_e.uniform(0.95, 0.99, n_e),
})
true_labels = pd.DataFrame({
    "label": rng_e.choice(["refund", "logistics"], n_e),   # 50% 正确
    "angry": rng_e.choice([0, 1], n_e),                    # 50% 为真
})

ev = DecisionModelEvaluator(questions=QUESTIONS)
report = ev.evaluate(true_labels, overconfident,
                     label_map={"intent": "label", "is_angry": "angry"})
check("eval_high_ece_choice", abs(report["intent"]["accuracy"] - 0.5) < 0.05 and
      report["intent"]["ece"] > 0.4,
      "acc={} ece={}".format(report["intent"]["accuracy"], report["intent"]["ece"]))
check("eval_high_ece_noul", report["is_angry"]["auc"] is not None and
      report["is_angry"]["ece"] > 0.4,
      "auc={} ece={}".format(report["is_angry"]["auc"], report["is_angry"]["ece"]))

calib = TemperatureCalibrator()
p_val = np.full(200, 0.95)
y_val = rng_e.choice([0, 1], 200)
calib.fit(p_val, y_val)
p_cal = calib.transform(np.full(200, 0.95))
ece_before, _ = expected_calibration_error(np.full(200, 0.95), y_val)
ece_after, _ = expected_calibration_error(np.asarray(p_cal), y_val)
check("calib_temperature_fitted", calib.temperature > 1.0 and
      0.3 < float(np.mean(p_cal)) < 1.0,
      "T={:.2f} mean_p_cal={:.3f}".format(calib.temperature, float(np.mean(p_cal))))
check("calib_reduces_ece", ece_after < ece_before,
      "before={:.3f} after={:.3f}".format(ece_before, ece_after))
c2 = TemperatureCalibrator()
c2.set_params({**c2.get_params(), "temperature": calib.temperature})
check("calib_params_roundtrip", abs(c2.temperature - calib.temperature) < 1e-12)

p_well = np.concatenate([np.full(100, 0.7), np.full(100, 0.3)])
y_well = np.concatenate([rng_e.binomial(1, 0.7, 100), rng_e.binomial(1, 0.3, 100)])
ece_well, bins_well = expected_calibration_error(p_well, y_well)
check("ece_well_calibrated", ece_well < 0.1 and len(bins_well) >= 2,
      "ece={:.3f}".format(ece_well))

print("================ SUMMARY ================")
print("PASS: {}, FAIL: {}".format(len(PASS), len(FAIL)))
if FAIL:
    print("FAILED:", FAIL)
    sys.exit(1)
print("ALL TESTS PASSED")
