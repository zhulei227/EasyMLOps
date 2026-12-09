# -*- coding: utf-8 -*-
"""
决策模型服务化部署模板（v0.2.13 新增）：把已装配的 DecisionModelPipe 暴露为
**Jev 兼容 HTTP 服务**（POST /v1/systemone），与 pipe 的 service 后端客户端
形成对偶——任何 easymlops 决策管道（laya 本地引擎/mock/自定义）都能一键服务化。

端点:
    POST /v1/systemone  body {"state": ..., "questions": {...} 可选}
        → 引擎 payload 原样透传（{"answers", "probabilities", "confidence", ...}）
          questions 未提供时使用 pipe 装配的默认题目
    GET  /health        → {"status": "ok", "model": ...}

依赖: fastapi + uvicorn（懒加载）。

Example:
    >>> from easymlops.llm import DecisionModelPipe, DecisionModelServer
    >>> pipe = DecisionModelPipe(questions=QUESTIONS, backend="laya", state_col="text")
    >>> pipe.fit(df)
    >>> server = DecisionModelServer(pipe)
    >>> server.run(host="0.0.0.0", port=8900)
    # 客户端: DecisionModelPipe(questions=..., backend="service",
    #                          api_base="http://localhost:8900")
"""

__all__ = ["DecisionModelServer"]


class DecisionModelServer(object):
    """把 DecisionModelPipe 暴露为 Jev 兼容 HTTP 服务（详见模块 docstring）。"""

    def __init__(self, pipe, include_state_in_response=True):
        if not hasattr(pipe, "_predict_state") or not hasattr(pipe, "questions"):
            raise Exception("serve expects a fitted easymlops.llm.DecisionModelPipe")
        self.pipe = pipe
        self.include_state_in_response = bool(include_state_in_response)

    def _payload(self, state, questions):
        if questions:
            # 动态题目: 直接用请求的 questions 调引擎(绕过 pipe 默认)
            engine = self.pipe._get_engine() if self.pipe.backend == "laya" else None
            if engine is not None:
                return engine.predict(state, questions)
            raise Exception("dynamic questions require the local laya backend; "
                            "service backend proxies questions at its own endpoint")
        return self.pipe._predict_state(state)

    def build_app(self):
        try:
            from fastapi import FastAPI
            from pydantic import BaseModel
        except ImportError:
            raise ImportError("serving requires fastapi: pip install fastapi uvicorn")

        server = self

        class SystemOneRequest(BaseModel):
            state: object
            questions: dict = None

        app = FastAPI(title="easymlops decision server")

        @app.post("/v1/systemone")
        def system_one(req: SystemOneRequest):
            try:
                payload = server._payload(req.state, req.questions)
            except Exception as exc:
                return {"error": str(exc)[:300]}
            if server.include_state_in_response and isinstance(payload, dict):
                payload = dict(payload)
                payload.setdefault("state", req.state)
            return payload

        @app.get("/health")
        def health():
            return {"status": "ok", "model": getattr(server.pipe, "model", None),
                    "backend": server.pipe.backend,
                    "questions": [q["name"] for q in server.pipe.questions]}

        return app

    def run(self, host="127.0.0.1", port=8900):
        """阻塞式启动服务（生产建议 uvicorn workers/gunicorn 托管 build_app()）。"""
        import uvicorn
        app = self.build_app()
        uvicorn.run(app, host=host, port=port, log_level="warning")
