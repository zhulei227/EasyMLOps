# -*- coding: utf-8 -*-
"""
模型注册表（v0.2.21 新增）：给文件级 save/load 补上版本化语义——

    register(pipe, name, metrics)  →  版本自增落盘(pipe.pkl + meta.json)
    set_production(name, version, gate)  →  指标门禁(gate 通过才提升)
    load(name, version=None, stage=None)  →  按版本/stage 加载
    rollback(name)  →  回滚到上一个 production 版本
    list_versions(name)  →  版本清单(含 metrics/stage/时间)

落盘布局:
    <registry_dir>/<name>/v1/{pipe.pkl, meta.json}
    <registry_dir>/<name>/production.json   # {"version": 3, ...}

与 DriftMonitor/audit_leakage 组成发布闭环: 训练 → 评估 → register(metrics)
→ set_production(gate) → 线上 DriftMonitor 监控。

Example:
    >>> from easymlops.core.registry import ModelRegistry
    >>> reg = ModelRegistry("./model_registry")
    >>> reg.register(pipe, "churn_lgbm", metrics={"auc": 0.92})
    >>> reg.set_production("churn_lgbm", 1, gate=lambda m: m["auc"] > 0.9)
    >>> pipe = reg.load("churn_lgbm")               # production 版本
    >>> reg.rollback("churn_lgbm")                  # 回滚到上一版
"""

import json
import os
import shutil

__all__ = ["ModelRegistry"]


class ModelRegistry(object):
    """文件系统级模型注册表（详见模块 docstring）。"""

    def __init__(self, registry_dir="./model_registry"):
        self.registry_dir = str(registry_dir)
        os.makedirs(self.registry_dir, exist_ok=True)

    # ---- 路径工具 ----
    def _model_dir(self, name):
        return os.path.join(self.registry_dir, name)

    def _version_dir(self, name, version):
        return os.path.join(self._model_dir(name), "v{}".format(int(version)))

    def _meta_path(self, name, version):
        return os.path.join(self._version_dir(name, version), "meta.json")

    def _pipe_path(self, name, version):
        return os.path.join(self._version_dir(name, version), "pipe.pkl")

    def _pointer_path(self, name):
        return os.path.join(self._model_dir(name), "production.json")

    def _read_json(self, path):
        with open(path, encoding="utf-8") as f:
            return json.load(f)

    def _write_json(self, path, obj):
        with open(path, "w", encoding="utf-8") as f:
            json.dump(obj, f, ensure_ascii=False, indent=2)

    # ---- 核心操作 ----
    def register(self, pipe, name, metrics=None, tags=None):
        """注册新版本（版本号自增）。返回版本号 int。

        注: 以完整对象 pickle 落盘(区别于框架 save 的 params-only 格式)，
        可凭空恢复任意 pipe 实例，无需调用方提供工厂。
        """
        if pipe is None:
            raise Exception("register requires a fitted pipe")
        model_dir = self._model_dir(name)
        os.makedirs(model_dir, exist_ok=True)
        versions = self.list_versions(name)
        version = (max((v["version"] for v in versions), default=0)) + 1
        vdir = self._version_dir(name, version)
        os.makedirs(vdir, exist_ok=True)
        import pickle
        with open(self._pipe_path(name, version), "wb") as f:
            pickle.dump(pipe, f)
        import easymlops
        meta = {"name": name, "version": version,
                "metrics": metrics or {}, "tags": tags or [],
                "stage": None,
                "pipe_class": "{}.{}".format(pipe.__class__.__module__,
                                             pipe.__class__.__name__),
                # pickle 恢复隐式绑定创建时的类定义, 显式记录库版本供
                # load 时比对告警(升级后旧版本兼容性无承诺)
                "easymlops_version": easymlops.__version__}
        self._write_json(self._meta_path(name, version), meta)
        return version

    def set_production(self, name, version, gate=None):
        """把指定版本提升为 production；gate(metrics)->bool 不通过则拒绝。"""
        meta_path = self._meta_path(name, version)
        if not os.path.exists(meta_path):
            raise Exception("version {} of '{}' not found".format(version, name))
        meta = self._read_json(meta_path)
        if gate is not None and not gate(meta.get("metrics") or {}):
            raise Exception("production gate rejected version {} of '{}': "
                            "metrics={}".format(version, name, meta.get("metrics")))
        meta["stage"] = "production"
        self._write_json(meta_path, meta)
        prev = None
        pointer_path = self._pointer_path(name)
        if os.path.exists(pointer_path):
            prev = self._read_json(pointer_path).get("version")
        self._write_json(pointer_path, {"version": int(version),
                                        "previous": prev,
                                        "metrics": meta.get("metrics")})
        return prev

    def load(self, name, version=None, stage=None):
        """加载 pipe；version=None 且 stage="production" 取 production 指针，
        否则取最新版本。"""
        if version is None and stage == "production":
            pointer_path = self._pointer_path(name)
            if not os.path.exists(pointer_path):
                raise Exception("no production version for '{}'".format(name))
            version = self._read_json(pointer_path)["version"]
        if version is None:
            versions = self.list_versions(name)
            if not versions:
                raise Exception("no versions registered for '{}'".format(name))
            version = max(v["version"] for v in versions)
        meta = self._read_json(self._meta_path(name, version)) \
            if os.path.exists(self._meta_path(name, version)) else {}
        reg_ver = meta.get("easymlops_version")
        if reg_ver:
            import easymlops
            if reg_ver != easymlops.__version__:
                print("[registry] warning: '{}' v{} was registered under "
                      "easymlops {}, but current is {} - pickle recovery "
                      "relies on class definitions, please verify behavior "
                      "or re-register".format(
                          name, version, reg_ver, easymlops.__version__))
        pipe_path = self._pipe_path(name, version)
        if not os.path.exists(pipe_path):
            raise Exception("artifact missing for '{}' v{}".format(name, version))
        import pickle
        with open(pipe_path, "rb") as f:
            return pickle.load(f)   # 完整对象恢复(含底层模型)

    def rollback(self, name):
        """回滚 production 到上一版本。返回回滚后的版本号。"""
        pointer_path = self._pointer_path(name)
        if not os.path.exists(pointer_path):
            raise Exception("no production pointer for '{}'".format(name))
        pointer = self._read_json(pointer_path)
        prev = pointer.get("previous")
        if prev is None:
            raise Exception("no previous version to roll back for '{}'".format(name))
        self.set_production(name, prev)
        return int(prev)

    def list_versions(self, name):
        """版本清单 [{version, metrics, tags, stage}]（按版本号升序）。"""
        model_dir = self._model_dir(name)
        if not os.path.isdir(model_dir):
            return []
        out = []
        for d in sorted(os.listdir(model_dir)):
            if not d.startswith("v"):
                continue
            meta_path = os.path.join(model_dir, d, "meta.json")
            if os.path.exists(meta_path):
                out.append(self._read_json(meta_path))
        return out

    def delete_version(self, name, version):
        """删除指定版本（production 指针指向的版本不可删）。"""
        pointer_path = self._pointer_path(name)
        if os.path.exists(pointer_path) and \
                self._read_json(pointer_path).get("version") == int(version):
            raise Exception("cannot delete production version {} of '{}'".format(
                version, name))
        vdir = self._version_dir(name, version)
        if os.path.isdir(vdir):
            shutil.rmtree(vdir)
