# -*- coding: utf-8 -*-
"""
决策模型 ONNX 导出（v0.2.21 新增）：把 laya Router 内部的 torch 决策模型
（ModernBERT encoder + 自定义 head，5 输入 → logits/act）导出为 ONNX，
供无 torch 环境的部署推理（onnxruntime）。

前向契约（laya agent.model）:
    (input_ids, attention_mask, marker_pos, marker_mask, qtype)
        → (logits, act)
输入张量由 laya 的 build_sequence/collate_items 从 (state, questions) 构建——
导出侧用一条真实 (state, questions) 样例做 dummy 输入。

Example:
    >>> from laya import Router
    >>> from easymlops.llm.export import export_decision_onnx
    >>> router = Router()
    >>> export_decision_onnx(router, "decision.onnx", state="hello",
    ...                      questions={"q1": {...}})
"""

__all__ = ["export_decision_onnx"]

import numpy as np


def export_decision_onnx(router, output_path: str, state: str,
                         questions: dict, model_name: str = None,
                         opset_version: int = 13):
    """导出决策模型本体为 ONNX。

    Args:
        router: laya.Router 实例（模型已缓存或可下载）
        output_path: 输出 .onnx 路径
        state: 样例 state 文本（构建 dummy 输入，须非空）
        questions: 样例 questions dict（laya 格式，choice/score/noul）
        model_name: laya 模型名（"english"/"multilingual"/"typed-decisions"）；
            None 时由 router.route 自动决定
        opset_version: ONNX opset（默认 13）

    Returns:
        dict: {"path":..., "agent_name":..., "inputs":[5 输入名],
               "max_logit_diff":..., "max_act_diff":..., "consistent": bool}
    """
    import torch

    agent = router.load(model_name) if model_name else \
        router.load(router.route(state, questions)["model"])
    laya_agent_mod = __import__("laya.agent", fromlist=["build_sequence",
                                                        "collate_items"])
    build_sequence = laya_agent_mod.build_sequence
    collate_items = laya_agent_mod.collate_items

    # 构建真实 dummy 输入
    q = agent._to_internal(questions[list(questions.keys())[0]])
    max_len = agent.cfg.get("max_len", 512)
    head_max_len = agent.cfg.get("head_max_len", 192)
    seq, markers = build_sequence(agent.tok, state, q, max_len, head_max_len)
    items = [{"ids": seq, "markers": markers,
              "qtype": laya_agent_mod.QTYPES[q["t"]]}]
    b = collate_items([items], agent.tok.pad_token_id)

    feeds = (b["input_ids"], b["attention_mask"], b["marker_pos"],
             b["marker_mask"], b["qtype"])
    agent.model.eval()
    with torch.no_grad():
        torch_logits, torch_act = agent.model(*[t.to(agent.device)
                                                for t in feeds])
    torch_logits = torch_logits.float().cpu()       # 原始 logits(未 softmax)
    torch_act = torch_act.float().cpu()             # 原始 act(未 softmax)

    torch.onnx.export(
        agent.model, tuple(t.cpu() for t in feeds), output_path,
        input_names=["input_ids", "attention_mask", "marker_pos",
                     "marker_mask", "qtype"],
        output_names=["logits", "act"],
        opset_version=opset_version)

    # onnxruntime 一致性验证
    import onnxruntime as ort
    sess = ort.InferenceSession(output_path)
    ort_feeds = {name: t.numpy() for name, t in
                 zip(["input_ids", "attention_mask", "marker_pos",
                      "marker_mask", "qtype"], feeds)}
    ort_out = sess.run(None, ort_feeds)
    diff_logits = float(np.abs(ort_out[0] - torch_logits.numpy()).max())
    diff_act = float(np.abs(ort_out[1] - torch_act.numpy()).max())
    # act 为原始 head 输出(值域大), float32 trace 用相对宽松阈值
    consistent = diff_logits < 1e-4 and \
        diff_act < max(1e-2, 1e-4 * float(np.abs(torch_act.numpy()).max()))
    return {"path": output_path,
            "agent_name": model_name or "auto",
            "inputs": ["input_ids", "attention_mask", "marker_pos",
                       "marker_mask", "qtype"],
            "max_logit_diff": diff_logits, "max_act_diff": diff_act,
            "consistent": consistent}
