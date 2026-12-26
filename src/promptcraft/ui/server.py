from pathlib import Path
import re

from ..paths import LOCAL, offline

offline()

import gradio as gr
import uvicorn
from fastapi import FastAPI, Request as HTTPRequest
from fastapi.responses import HTMLResponse, JSONResponse
from pydantic import BaseModel, Field

from ..generators.runtime import infer as run_generator
from typing import Literal
import secrets
import threading
from ..core.models import Request, Result, label, render, validate
from ..storage.store import Store

UI = Path(__file__).parent


class Payload(BaseModel):
    version: Literal["B1", "B2", "M1", "M2"] = "B1"
    base: Literal["qwen4", "qwen17"] = "qwen4"
    preview: str | None = None
    request: Request
    parent: str | None = None
    started: int = 0
    history: bool = False
    training: bool = False
    reason: str = ""
    intervals: list[tuple[int, int]] = []


class Copy(BaseModel):
    version: str
    block: str | None = Field(None, pattern=r"^s\d{1,4}$")


class Feedback(BaseModel):
    id: str
    pasted: str = ""
    reworks: int | None = Field(None, ge=0)
    feedback: str = ""


def view(result):
    return {
        "result": result.model_dump(by_alias=True),
        "text": render(result),
        "labels": [label(b) for b in result.blocks],
    }


def create_app(path=None):
    store = Store(path or LOCAL / "promptcraft.sqlite3")
    app = FastAPI(docs_url=None, redoc_url=None, openapi_url=None)

    @app.middleware("http")
    async def local(request: HTTPRequest, call_next):
        if request.url.path.startswith("/pc/"):
            origin = request.headers.get("origin")
            if (
                request.headers.get("x-promptcraft") != "1"
                or request.url.hostname not in {"127.0.0.1", "localhost", "testserver"}
                or (origin and origin != str(request.base_url).rstrip("/"))
            ):
                return JSONResponse({"detail": "仅限本机工作台访问"}, status_code=403)
        root = request.url.path == "/" and request.method == "GET"
        if root:
            request.scope["headers"] = [
                (k, v) for k, v in request.scope["headers"] if k != b"accept-encoding"
            ]
        response = await call_next(request)
        if root and response.status_code == 200:
            # Gradio 6.5.1 默认引入 CDN iframe 脚本和 Google 字体预连接。
            body = b"".join([part async for part in response.body_iterator])
            body = re.sub(
                rb'<link\s+rel="preconnect"[^>]*>|<script\s+src="https://[^"]+"[^>]*></script>',
                b"",
                body,
            )
            response = HTMLResponse(body)
            response.headers["Content-Security-Policy"] = (
                "default-src 'self' blob: data:; script-src 'self' 'unsafe-inline' 'unsafe-eval' blob:; "
                "style-src 'self' 'unsafe-inline'; frame-ancestors 'none'; form-action 'self'"
            )
        response.headers["Cache-Control"] = "no-store"
        return response

    @app.exception_handler(ValueError)
    async def invalid(_, exc):
        return JSONResponse({"detail": str(exc)}, status_code=400)

    pending = {}
    lock = threading.Lock()

    @app.post("/pc/generate")
    def infer(data: Payload):
        result, trace = run_generator(data.request, data.version, data.base)
        if result.status == "clarify":
            return view(result)
        token = secrets.token_hex(24)

        def expire():
            with lock:
                pending.pop(token, None)

        with lock:
            pending[token] = (data, result, trace)
        timer = threading.Timer(600, expire)
        timer.daemon = True
        timer.start()
        return {**view(result), "preview": token}

    @app.post("/pc/save")
    def save(data: Payload):
        if data.preview:
            with lock:
                cached = pending.pop(data.preview, None)
            if not cached or cached[0] != data.model_copy(update={"preview": None}):
                raise ValueError("预览已过期，请重新预览")
            _, result, trace = cached
        else:
            result, trace = run_generator(data.request, data.version, data.base)
        if result.status == "clarify":
            return view(result)
        validate(result, data.request.scene)
        return {
            **view(result),
            **store.save(
                data.request,
                result,
                data.parent,
                data.started,
                data.history,
                data.training,
                data.reason,
                data.intervals,
                trace,
            ),
        }

    @app.post("/pc/copy")
    def copied(data: Copy):
        return {"id": store.copy(data.version, data.block)}

    @app.post("/pc/confirm")
    def confirm(data: Feedback):
        store.confirm(data.id, data.pasted, data.reworks, data.feedback)
        return {"ok": True}

    @app.get("/pc/history")
    def history():
        return store.history()

    @app.get("/pc/history/{key}")
    def record(key: str):
        record = store.record(key)
        for version in record["versions"]:
            version.update(view(Result.model_validate(version["result"])))
        return record

    @app.put("/pc/history/{key}/active/{version}")
    def activate(key: str, version: str):
        store.activate(key, version)
        return {"ok": True}

    @app.delete("/pc/history/{key}")
    def delete(key: str):
        store.delete(key)
        return {"ok": True}

    @app.put("/pc/history/{key}")
    def authorize(key: str, allowed: bool):
        store.authorize(key, allowed)
        return {"ok": True}

    with gr.Blocks(title="PromptCraft · 制作指令", analytics_enabled=False) as demo:
        gr.HTML(
            value=(UI / "workbench.html").read_text("utf8"),
            apply_default_css=False,
            js_on_load=(UI / "workbench.js").read_text("utf8"),
        )
    return gr.mount_gradio_app(
        app,
        demo,
        path="/",
        server_name="127.0.0.1",
        footer_links=[],
        blocked_paths=[str(LOCAL)],
        enable_monitoring=False,
        ssr_mode=False,
        theme=gr.themes.Base(font=["Microsoft YaHei", "sans-serif"]),
        css=(UI / "workbench.css").read_text("utf8"),
    )


def launch(port):
    uvicorn.run(create_app(), host="127.0.0.1", port=port, access_log=False)
