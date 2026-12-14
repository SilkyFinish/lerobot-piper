"""Operator page for a local v4_moe_bert service and the lab's two PiPER followers."""

import argparse
import json
import threading
from contextlib import asynccontextmanager
from pathlib import Path

import uvicorn
from fastapi import FastAPI, HTTPException, Request
from fastapi.middleware.trustedhost import TrustedHostMiddleware
from fastapi.responses import HTMLResponse
from pydantic import BaseModel, Field

from lerobot.piper_deploy.policy_client import PolicyClient
from lerobot.piper_deploy.policy_runner import Runner


class Command(BaseModel):
    op: str
    token: str = Field(default="", max_length=80)
    version: int = -1
    task: str = Field(default="", max_length=300)
    steps: int = Field(default=32, ge=1, le=3600, strict=True)
    confirmed: bool = Field(default=False, strict=True)
    home: tuple[int, ...] = Field(default=(), max_length=7)


def read_home():
    profile = json.loads(Path(__file__).with_name("mem_collect_home.json").read_text(encoding="utf-8"))
    pose = (*profile["joint_mdeg"], profile["gripper_um"])
    if len(pose) != 7 or any(type(v) is not int for v in pose):
        raise ValueError("请核对 mem_collect_home.json")
    return pose


def create_app(runner):
    @asynccontextmanager
    async def lifespan(app):
        thread = threading.Thread(target=runner.run, name="piper-deploy")
        thread.start()
        try:
            yield
        finally:
            runner.shutdown.set()
            thread.join()

    app = FastAPI(lifespan=lifespan, docs_url=None, redoc_url=None, openapi_url=None)
    app.add_middleware(TrustedHostMiddleware, allowed_hosts=["127.0.0.1", "localhost"])

    @app.middleware("http")
    async def private(request: Request, call_next):
        response = await call_next(request)
        response.headers.update(
            {
                "Cache-Control": "no-store",
                "X-Frame-Options": "DENY",
                "Cross-Origin-Resource-Policy": "same-origin",
            }
        )
        return response

    @app.get("/", response_class=HTMLResponse)
    async def index():
        return Path(__file__).with_suffix(".html").read_text(encoding="utf-8")

    @app.get("/status")
    async def status():
        return runner.view

    @app.post("/control", status_code=202)
    async def control(request: Request, cmd: Command):
        if request.headers.get("origin") != "http://" + request.headers.get("host", ""):
            raise HTTPException(403, "仅接受同源操作")
        try:
            runner.command(cmd)
        except ValueError as exc:
            raise HTTPException(409, str(exc)) from None
        return {"accepted": True}

    return app


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--port", type=int, default=8766)
    parser.add_argument("--policy-port", type=int, default=10010)
    parser.add_argument(
        "--allow-motion", action="store_true", help="Allow explicitly confirmed follower control"
    )
    args = parser.parse_args()
    runner = Runner(lambda: PolicyClient(args.policy_port), read_home(), allow_motion=args.allow_motion)
    uvicorn.run(create_app(runner), host="127.0.0.1", port=args.port, access_log=False)


if __name__ == "__main__":
    main()
