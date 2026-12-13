"""同源 API。运行：uvicorn obsplan.api:app --host 127.0.0.1 --port 8000 --workers 1。"""
from __future__ import annotations

import json
import math
import os
import re
import secrets
from datetime import date as Date, datetime, timedelta, timezone
from pathlib import Path
from typing import Literal
from urllib.parse import urlsplit

from fastapi import FastAPI, Header, HTTPException, Request
from fastapi.responses import FileResponse, JSONResponse
from pydantic import BaseModel, ConfigDict, Field, StrictBool, StrictInt, field_validator, model_validator

from . import algorithms, env_options
from .config import SCHEME_DIR
from .jobs import Conflict, QueueFull, Store, public_run
from .submission import START, END, END_EXCLUSIVE, POLICY, utc


def max_station_days() -> int | None:
    """在线计算允许的最大"天数 × 站点数"（环境变量 OBSPLAN_MAX_STATION_DAYS；不设 = 不限）。
    小内存服务器上设成实测跑得动的规模，超出的请求在提交时就拒绝，不等计算进程被系统杀掉。"""
    value = os.environ.get("OBSPLAN_MAX_STATION_DAYS", "").strip()
    return int(value) if value else None


class EnvironmentRequest(BaseModel):
    """环境因素（加分项），字段含义见 obsplan/env_options.py；全部默认关。"""
    model_config = ConfigDict(extra="forbid")
    enabled: StrictBool = False
    weather_replay: StrictBool = False
    weather_aware: StrictBool = False
    moon: StrictBool = False
    moon_sep_deg: float = Field(default=30.0, ge=5, le=90)
    brightness: StrictBool = False
    limiting_mag: float = Field(default=15.0, ge=5, le=25)

    @field_validator("moon_sep_deg", "limiting_mag")
    @classmethod
    def quantize_half(cls, value: float) -> float:
        if not math.isfinite(value):
            raise ValueError("参数必须是有限数值")
        return round(float(value) * 2.0) / 2.0


class PlanRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")
    date: Date = Date(2026, 7, 31)
    days: StrictInt = Field(default=7, ge=1, le=7)
    stations: list[StrictInt] = Field(default_factory=lambda: list(range(1, 11)), min_length=1, max_length=10)
    algo: str = "H"        # 按算法注册表校验（内置 H/E/B + 插件）
    tier: Literal["fast", "recommended", "ten"] = "recommended"
    edge_margin_s: Literal[0, 3, 5] = 5
    norad_policy: Literal["accept_all", "five_digit_only"] = "accept_all"
    environment: EnvironmentRequest | None = None

    @field_validator("algo")
    @classmethod
    def known_algorithm(cls, value):
        if value not in algorithms.ids():
            raise ValueError(f"未知算法「{value}」，可用：{'、'.join(algorithms.ids())}")
        return value

    @model_validator(mode="after")
    def bounds(self):
        start = datetime.combine(self.date, datetime.min.time(), tzinfo=timezone.utc)
        if start < START or start + timedelta(days=self.days) > END_EXCLUSIVE:
            raise ValueError("规划日期和天数必须完全位于 2026-07-31 至 2026-08-06")
        if len(set(self.stations)) != len(self.stations) or any(s < 1 or s > 10 for s in self.stations):
            raise ValueError("站点必须为 1 至 10 的不重复整数")
        self.stations.sort()
        limit = max_station_days()
        if limit is not None and self.days * len(self.stations) > limit:
            raise ValueError(f"这台服务器在线最多算「天数 × 站点数」= {limit}（本次 {self.days} × {len(self.stations)}）。"
                             "完整的 7 天 10 站请看首页的正式结果，或在本机运行。")
        return self


def create_app(root=None):
    store = Store(root or os.environ.get("OBSPLAN_STORE", SCHEME_DIR / "outputs" / "service"))
    app = FastAPI(title="Observation Planner", version="1.0.0")
    app.state.store = store

    @app.middleware("http")
    async def session(request: Request, call_next):
        # Native same-origin UI; no permissive CORS, and reject cross-site writes.
        if request.method not in ("GET", "HEAD", "OPTIONS"):
            origin = request.headers.get("origin")
            if (origin and urlsplit(origin).netloc != request.headers.get("host")) or \
                    request.headers.get("sec-fetch-site") == "cross-site":
                return JSONResponse({"detail": "不接受跨站请求"}, status_code=403)
            if int(request.headers.get("content-length", "0") or 0) > 16384:
                return JSONResponse({"detail": "请求过大"}, status_code=413)
        sid = request.cookies.get("obsplan_session", "")
        fresh = not re.fullmatch(r"[A-Za-z0-9_-]{43}", sid)
        if fresh:
            sid = secrets.token_urlsafe(32)
        request.state.owner = sid
        response = await call_next(request)
        if fresh:
            response.set_cookie("obsplan_session", sid, httponly=True, samesite="strict", max_age=30 * 86400,
                                secure=os.environ.get("OBSPLAN_SECURE_COOKIE") == "1", path="/api")
        response.headers["Cache-Control"] = "no-store"
        return response

    @app.exception_handler(Conflict)
    async def conflict(request, exc):
        return JSONResponse({"detail": str(exc)}, status_code=409)

    @app.exception_handler(QueueFull)
    async def full(request, exc):
        return JSONResponse({"detail": str(exc)}, status_code=429, headers={"Retry-After": "10"})

    def owned(rid, request):
        try:
            return store.get(rid, request.state.owner)
        except KeyError:
            raise HTTPException(404, "找不到本会话的运行记录") from None

    @app.get("/api/health")
    def health():
        return {"status": "ok", "rules": POLICY["version"], **store.health()}

    @app.get("/api/config")
    def config():
        defaults = PlanRequest.model_construct().model_dump(mode="json")   # 不经校验：默认是完整场景
        return {"start": utc(START), "end": utc(END), "algorithms": algorithms.ids(),
                "tiers": ["fast", "recommended", "ten"], "edge_margins": [0, 3, 5],
                "max_station_days": max_station_days(), "defaults": defaults, "policy": POLICY,
                "presets": [p["id"] for p in presets()]}

    @app.get("/api/algorithms")
    def algorithm_list():
        algs, skipped = algorithms.snapshot()
        scheme_root = SCHEME_DIR.resolve()
        dirs = [str(p.relative_to(scheme_root)) if p.is_relative_to(scheme_root) else f"<external>/{p.name}"
                for p in algorithms.plugin_dirs()]
        return {"algorithms": [a.public() for a in algs], "default": "H",
                "skipped": skipped, "plugin_dirs": dirs}

    @app.get("/api/algorithms/template")
    def algorithm_template():
        path = SCHEME_DIR / "plugins" / "algorithms" / "_template.py"
        if not path.is_file():
            raise HTTPException(404, "没有找到算法模板")
        return {"filename": "plugins/algorithms/_template.py", "template": path.read_text(encoding="utf-8")}

    @app.get("/api/presets")
    def preset_list():
        return {"presets": presets()}

    def preset_dir(pid):
        found = next((p for p in presets() if p["id"] == pid), None)
        if found is None:
            raise HTTPException(404, "没有这份预置结果")
        return PRESET_ROOT / pid

    @app.get("/api/presets/{pid}/result")
    def preset_result(pid: str):
        folder = preset_dir(pid)
        data = json.loads((folder / "result.json").read_text(encoding="utf-8"))
        data["preset"] = json.loads((folder / "preset.json").read_text(encoding="utf-8"))
        data["files"] = {key: f"/api/presets/{pid}/files/{key}" for key in FILENAMES
                         if (folder / FILENAMES[key]).exists()}
        return data

    @app.get("/api/presets/{pid}/files/{kind}")
    def preset_download(pid: str, kind: str):
        folder = preset_dir(pid)
        if kind not in FILENAMES or not (folder / FILENAMES[kind]).is_file():
            raise HTTPException(404, "没有这个文件")
        path = folder / FILENAMES[kind]
        return FileResponse(path, media_type="text/csv; charset=utf-8" if kind == "csv" else "application/json",
                            filename=f"{pid}-{path.name}")

    @app.post("/api/runs", status_code=202)
    def submit(body: PlanRequest, request: Request, idempotency_key: str = Header(min_length=8, max_length=128)):
        if not re.fullmatch(r"[A-Za-z0-9_-]+", idempotency_key):
            raise HTTPException(422, "提交标识只能包含字母、数字、下划线和连字符")
        payload = body.model_dump(mode="json")
        env = env_options.normalize(payload.pop("environment", None))
        if env:                                  # 全关 = 与没有这个字段完全相同（请求记录里也不出现）
            payload["environment"] = env
        row, created = store.submit(request.state.owner, idempotency_key, payload)
        return JSONResponse({**public_run(row), "created_new": created}, status_code=202 if created else 200)

    @app.get("/api/runs")
    def listing(request: Request):
        return {"runs": [public_run(row) for row in store.list(request.state.owner)]}

    @app.get("/api/runs/{rid}")
    def status(rid: str, request: Request):
        return {**public_run(owned(rid, request)), "worker_online": store.health()["worker_online"]}

    @app.post("/api/runs/{rid}/validate", status_code=202)
    def validate_run(rid: str, request: Request):
        owned(rid, request)
        return public_run(store.validate(rid, request.state.owner))

    def artifact(row, filename, revision=None):
        revision = row["revision"] if revision is None else revision
        if revision < 1 or revision > row["revision"]:
            raise HTTPException(409, "此结果版本尚未就绪")
        path = store.artifact_dir(row["id"], revision) / filename
        if not path.is_file():
            raise HTTPException(404, "此版本没有该文件")
        return path, revision

    @app.get("/api/runs/{rid}/result")
    def result(rid: str, request: Request):
        row = owned(rid, request)
        path, revision = artifact(row, "result.json")
        data = json.loads(path.read_text(encoding="utf-8"))
        data["run"] = public_run(row)
        data["files"] = {key: f"/api/runs/{rid}/files/{key}?revision={revision}"
                         for key in FILENAMES if (path.parent / FILENAMES[key]).exists()}
        return data

    @app.get("/api/runs/{rid}/files/{kind}")
    def download(rid: str, kind: str, request: Request, revision: int | None = None):
        row = owned(rid, request)
        if kind not in FILENAMES:
            raise HTTPException(404, "未知文件类型")
        path, rev = artifact(row, FILENAMES[kind], revision)
        return FileResponse(path, media_type="text/csv; charset=utf-8" if kind == "csv" else "application/json",
                            filename=f"{rid}-v{rev}-{path.name}")

    return app


FILENAMES = {"submission": "submission.json", "csv": "plan.csv", "summary": "summary.json",
             "validation": "validation.json"}
# 预置结果（随仓库发布、只读、所有人可看）：每份一个文件夹，scripts/make_web_presets.py 生成
PRESET_ROOT = Path(os.environ.get("OBSPLAN_PRESETS", SCHEME_DIR / "results" / "web_presets"))


def presets() -> list[dict]:
    out = []
    if PRESET_ROOT.is_dir():
        for folder in sorted(PRESET_ROOT.iterdir()):
            meta = folder / "preset.json"
            if folder.is_dir() and meta.is_file() and (folder / "result.json").is_file():
                out.append({"id": folder.name, **json.loads(meta.read_text(encoding="utf-8"))})
    return out
app = create_app()
