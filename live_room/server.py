# -*- coding: utf-8 -*-
"""Zero-Disk-I/O Async FastAPI Server for Single-<video> MSE Gapless Douyin AI Beauty Live Room."""
from __future__ import annotations

import os
import threading
import time
from contextlib import asynccontextmanager
from pathlib import Path

from fastapi import FastAPI, HTTPException, Request
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import HTMLResponse, JSONResponse, Response
from pydantic import BaseModel

from clip_store import DouyinRoomStore, RUN_ID
from render_engine import DouyinRenderEngine

PROJ_DIR = Path(__file__).resolve().parents[1]
BASE_DIR = Path(os.getenv("DOUYIN_LIVE_DIR", "/content/douyin_live"))
WEB_DIR = Path(__file__).resolve().parent / "web"
CLIPS_DIR = BASE_DIR / "clips"

_default_anchor = (
    BASE_DIR / "streamer_anchor.png"
    if (BASE_DIR / "streamer_anchor.png").is_file()
    else PROJ_DIR / "assets" / "streamer_anchor.png"
)
ANCHOR_PATH = Path(os.getenv("DOUYIN_ANCHOR", str(_default_anchor)))

store = DouyinRoomStore(clips_dir=CLIPS_DIR, anchor_720p_path=ANCHOR_PATH)
engine = DouyinRenderEngine(anchor_720p_path=ANCHOR_PATH, store=store, num_steps=2, enable_aot=True)

_rate_lock = threading.Lock()
_last_comment_ip: dict[str, float] = {}


@asynccontextmanager
async def lifespan(_app: FastAPI):
    engine.start()
    yield
    engine.stop()


app = FastAPI(title="Douyin Pure-Sultry Live Room", lifespan=lifespan)
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)


class CommentReq(BaseModel):
    user: str = "哥哥"
    text: str


class GiftReq(BaseModel):
    user: str = "榜一大哥"
    gift_name: str = "小心心"
    gift_icon: str = "💖"


class LikeReq(BaseModel):
    count: int = 1


@app.get("/", response_class=HTMLResponse)
async def index():
    html_path = WEB_DIR / "index.html"
    html_str = html_path.read_text(encoding="utf-8").replace("__RUN_ID__", RUN_ID)
    return HTMLResponse(
        content=html_str,
        headers={"Cache-Control": "no-cache, no-store, must-revalidate"},
    )


@app.get("/api/poster")
async def api_poster():
    return Response(
        content=store.poster_bytes,
        media_type="image/jpeg",
        headers={"Cache-Control": "no-cache, no-store, must-revalidate"},
    )


@app.get("/clips/{filename}")
async def serve_clip(filename: str):
    if "/" in filename or "\\" in filename or ".." in filename or not filename.endswith(".mp4"):
        raise HTTPException(status_code=400, detail="Invalid clip filename")
    clip_id = filename[:-4]
    data = store.get_clip_bytes(clip_id)
    if data is None:
        raise HTTPException(status_code=404, detail="Clip expired or missing")
    return Response(
        content=data,
        media_type="video/mp4",
        headers={"Cache-Control": "public, max-age=180", "Access-Control-Allow-Origin": "*"},
    )


@app.get("/api/idle_pack")
async def api_idle_pack():
    return JSONResponse(
        {"live": engine.phase == "live", "clips": store.get_idle_pack()},
        headers={"Cache-Control": "no-store"},
    )


@app.get("/api/next_reply")
async def api_next_reply(cid: str = "anon"):
    rep = store.pop_unseen_reply_for_client(cid)
    return JSONResponse(
        {"has_reply": rep is not None, "clip": rep},
        headers={"Cache-Control": "no-store"},
    )


@app.get("/api/next_clip")
async def api_next_clip(cid: str = "anon"):
    return JSONResponse(store.next_clip_for_client(cid), headers={"Cache-Control": "no-store"})


@app.get("/api/state")
async def api_state(request: Request, cid: str = ""):
    ip = request.headers.get("cf-connecting-ip") or (request.client.host if request.client else "anon")
    v_key = cid[:24] if cid else ip
    viewers = store.touch_viewer(v_key)
    return JSONResponse(
        {
            "live": engine.phase == "live",
            "phase": engine.phase,
            "phase_detail": engine.phase_detail,
            "viewers": viewers,
            "likes": store.likes_total,
            "pending_comments": store.pending_count(),
            "currently_replying": store.currently_replying,
            "has_unseen_reply": store.has_unseen_reply(v_key),
            "avg_render_s": engine.avg_render_s(),
            "replies_rendered": engine.replies_rendered,
            "danmaku": list(store.danmaku_feed)[-25:],
        },
        headers={"Cache-Control": "no-store"},
    )


@app.post("/api/comment")
async def api_comment(req: CommentReq, request: Request):
    ip = request.headers.get("cf-connecting-ip") or (request.client.host if request.client else "anon")
    now = time.time()
    with _rate_lock:
        if now - _last_comment_ip.get(ip, 0.0) < 1.2:
            raise HTTPException(status_code=429, detail="发弹幕太快啦，稍等一秒哦~")
        _last_comment_ip[ip] = now

    txt = (req.text or "").strip()
    if not txt:
        raise HTTPException(status_code=400, detail="说点什么再发送吧~")
    job, pos = store.enqueue_comment(req.user, txt, is_gift=False)
    return {"ok": True, "job_id": job.job_id, "queue_pos": pos, "eta_seconds": round(3.0 * pos, 1)}


@app.post("/api/gift")
async def api_gift(req: GiftReq, request: Request):
    ip = request.headers.get("cf-connecting-ip") or (request.client.host if request.client else "anon")
    now = time.time()
    with _rate_lock:
        if now - _last_comment_ip.get(ip, 0.0) < 1.2:
            raise HTTPException(status_code=429, detail="送礼太快啦~")
        _last_comment_ip[ip] = now

    job, pos = store.enqueue_comment(
        req.user,
        req.gift_name or "小心心",
        is_gift=True,
        gift_icon=req.gift_icon or "💖",
    )
    store.add_likes(10)
    return {"ok": True, "job_id": job.job_id, "queue_pos": pos, "eta_seconds": 3.0}


@app.post("/api/like")
async def api_like(req: LikeReq):
    total = store.add_likes(req.count)
    return {"ok": True, "likes": total}
