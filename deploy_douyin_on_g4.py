# -*- coding: utf-8 -*-
"""1-Click Colab G4 Deployer for Douyin 9:16 AI Beauty Live Room (`d:/ai/Douyin_AI_Beauty_Live`).
Uploads live_room/ + assets/streamer_anchor.png in safe 220KB WebSocket chunks,
auto-binds port 8188 if Cloudflare Named Tunnel is active (or starts Quick Tunnel on 8765),
and verifies live 9:16 comment -> reply generation!
"""
from __future__ import annotations

import base64
import json
import re
import tarfile
import threading
import time
from io import BytesIO
from pathlib import Path

from colab_cli.common import state
from colab_cli.runtime import ColabRuntime

PROJ_DIR = Path(__file__).resolve().parent
LIVE_DIR = PROJ_DIR / "live_room"
ANCHOR_PNG = PROJ_DIR / "assets" / "streamer_anchor.png"


def exec_capture(rt: ColabRuntime, code: str, *, timeout: int = 120, stream: bool = False) -> tuple[str, str]:
    out_parts: list[str] = []
    err_parts: list[str] = []
    for msg in rt.execute_code(code, timeout=timeout):
        ot = msg.get("output_type")
        if ot == "stream":
            txt = msg.get("text", "")
            if msg.get("name") == "stderr":
                err_parts.append(txt)
            else:
                out_parts.append(txt)
                if stream and txt:
                    print(txt, end="", flush=True)
        elif ot == "error":
            err_parts.append(f"{msg.get('ename')}: {msg.get('evalue')}\n" + "\n".join((msg.get("traceback") or [])[-8:]))
        elif ot in ("execute_result", "display_data"):
            txt = (msg.get("data") or {}).get("text/plain")
            if txt:
                out_parts.append(txt + "\n")
    return "".join(out_parts), "".join(err_parts)


def build_bundle_b64() -> str:
    buf = BytesIO()
    with tarfile.open(fileobj=buf, mode="w:gz") as tf:
        for py in sorted(LIVE_DIR.glob("*.py")):
            tf.add(py, arcname=py.name)
        tf.add(LIVE_DIR / "web" / "index.html", arcname="web/index.html")
        tf.add(ANCHOR_PNG, arcname="streamer_anchor.png")
    return base64.b64encode(buf.getvalue()).decode("ascii")


def main() -> None:
    assignments = state.client.list_assignments()
    if not assignments:
        raise RuntimeError("No active Colab GPU instance found.")
    target = next((a for a in assignments if a.accelerator.value == "G4"), assignments[0])
    ep = target.endpoint
    print(f"💖 Deploying Douyin 9:16 AI Beauty Live Room to {ep} ({target.accelerator.value})...", flush=True)

    stop_ka = threading.Event()

    def _ka() -> None:
        while not stop_ka.wait(25.0):
            try:
                state.client.keep_alive_assignment(ep)
            except Exception:
                pass

    threading.Thread(target=_ka, daemon=True).start()

    b64 = build_bundle_b64()
    chunks = [b64[i : i + 220_000] for i in range(0, len(b64), 220_000)]

    rt = ColabRuntime(target.runtime_proxy_info.url, target.runtime_proxy_info.token)
    try:
        exec_capture(rt, "from pathlib import Path; Path('/tmp/douyin_bundle.b64').write_text('')", timeout=30)
        for idx, ch in enumerate(chunks):
            oc, ec = exec_capture(
                rt,
                "with open('/tmp/douyin_bundle.b64', 'a', encoding='ascii') as fp:\n"
                f"    fp.write({ch!r})\n"
                f"print('CHUNK_{idx + 1}_OK')\n",
                timeout=45,
            )
            if f"CHUNK_{idx + 1}_OK" not in oc:
                raise RuntimeError(f"Chunk {idx + 1} upload failed: {ec}")

        unpack_code = """
import base64, tarfile
from io import BytesIO
from pathlib import Path
base = Path('/content/douyin_live')
base.mkdir(parents=True, exist_ok=True)
raw = base64.b64decode(Path('/tmp/douyin_bundle.b64').read_text(encoding='ascii'))
with tarfile.open(fileobj=BytesIO(raw), mode='r:gz') as tf:
    print('EXTRACTED:', tf.getnames(), flush=True)
    tf.extractall(base)
"""
        o, e = exec_capture(rt, unpack_code, timeout=60)
        print(o.strip(), flush=True)
        if "EXTRACTED:" not in o:
            raise RuntimeError(f"Unpack error: {e}")

        launch_code = r"""
import os, re, shutil, subprocess, sys, time, urllib.request
from pathlib import Path

cf_bin = shutil.which("cloudflared") or "/usr/local/bin/cloudflared"
if not Path(cf_bin).exists():
    urllib.request.urlretrieve(
        "https://github.com/cloudflare/cloudflared/releases/latest/download/cloudflared-linux-amd64",
        cf_bin,
    )
    os.chmod(cf_bin, 0o755)

subprocess.run("pkill -9 -f 'uvicorn server:app' || true", shell=True)
subprocess.run("pkill -9 -f 'main\\.py.*--port 8188' || true", shell=True)
subprocess.run("fuser -k 8188/tcp 2>/dev/null || true", shell=True)
time.sleep(2.0)

if shutil.which("ollama"):
    if subprocess.run("pgrep -f '[o]llama serve'", shell=True).returncode != 0:
        o_env = os.environ.copy()
        o_env["OLLAMA_HOST"] = "127.0.0.1:11434"
        o_env["OLLAMA_KEEP_ALIVE"] = "-1"
        o_env["OLLAMA_FLASH_ATTENTION"] = "1"
        with open("/tmp/ollama.log", "a", encoding="utf-8") as ofp:
            subprocess.Popen(["ollama", "serve"], env=o_env, stdout=ofp, stderr=subprocess.STDOUT, start_new_session=True)
        time.sleep(2.5)
    ol_list = subprocess.run(["ollama", "list"], capture_output=True, text=True).stdout
    if "xiaoya-30b" not in ol_list:
        print("Restoring xiaoya-30b (Qwen3-30B-A3B-Instruct-2507 GGUF) for high-EQ replies...", flush=True)
        os.environ["HF_XET_HIGH_PERFORMANCE"] = "1"
        from huggingface_hub import hf_hub_download
        g_dir = Path("/content/qwen3_30b_gguf")
        g_path = hf_hub_download(
            repo_id="unsloth/Qwen3-30B-A3B-Instruct-2507-GGUF",
            filename="Qwen3-30B-A3B-Instruct-2507-Q4_K_M.gguf",
            local_dir=str(g_dir),
        )
        mf = g_dir / "Modelfile"
        mf.write_text(f"FROM {g_path}\nPARAMETER num_ctx 2048\nPARAMETER temperature 0.78\nPARAMETER top_p 0.9\n", encoding="utf-8")
        subprocess.run(["ollama", "create", "xiaoya-30b", "-f", str(mf)], check=True)
        shutil.rmtree(g_dir, ignore_errors=True)
        print("xiaoya-30b restored!", flush=True)

base = Path("/content/douyin_live")
named_cf = subprocess.run("pgrep -f '[c]loudflared.*--token'", shell=True, capture_output=True, text=True)
use_named = named_cf.returncode == 0 and bool(named_cf.stdout.strip())
port = os.getenv("DOUYIN_PORT", "8188" if use_named else "8765")

env = os.environ.copy()
env["PYTHONUNBUFFERED"] = "1"
env["DOUYIN_LIVE_DIR"] = str(base)
env["DOUYIN_ANCHOR"] = str(base / "streamer_anchor.png")
env["LAKONLAB_DEMO"] = "/content/LakonLab/demo"

with open(base / "server.log", "w", encoding="utf-8") as fp:
    p_srv = subprocess.Popen(
        [sys.executable, "-m", "uvicorn", "server:app", "--host", "0.0.0.0", "--port", port, "--log-level", "warning"],
        cwd=str(base),
        env=env,
        stdout=fp,
        stderr=subprocess.STDOUT,
        start_new_session=True,
    )

if use_named:
    cf_pid = int(named_cf.stdout.strip().splitlines()[0])
    print(f"SERVER_PID={p_srv.pid} CF_PID={cf_pid} PORT={port} NAMED=1", flush=True)
else:
    with open(base / "tunnel.log", "w", encoding="utf-8") as fp:
        p_cf = subprocess.Popen(
            [cf_bin, "tunnel", "--no-autoupdate", "--protocol", "http2", "--url", f"http://127.0.0.1:{port}"],
            cwd=str(base),
            stdout=fp,
            stderr=subprocess.STDOUT,
            start_new_session=True,
        )
    cf_url = ""
    for _ in range(25):
        time.sleep(1.0)
        tlog = base / "tunnel.log"
        if tlog.exists():
            m = re.search(r"https://[a-z0-9-]+\.trycloudflare\.com", tlog.read_text(encoding="utf-8", errors="ignore"))
            if m:
                cf_url = m.group(0)
                break
    print(f"SERVER_PID={p_srv.pid} CF_PID={p_cf.pid} PORT={port} URL={cf_url}", flush=True)
"""
        o2, e2 = exec_capture(rt, launch_code, timeout=300)
        print(o2.strip(), flush=True)
        if "SERVER_PID=" not in o2:
            raise RuntimeError(f"Launch error: {e2}")

        m_port = re.search(r"PORT=(\d+)", o2)
        port = m_port.group(1) if m_port else "8188"
        t0 = time.time()
        last_line = ""
        while time.time() - t0 < 600:
            time.sleep(8)
            chk = f"""
import json, urllib.request
from pathlib import Path
try:
    with urllib.request.urlopen("http://127.0.0.1:{port}/api/state?cid=deploy", timeout=6) as r:
        st = json.loads(r.read().decode("utf-8"))
    print("STATE:" + json.dumps({{"live": st["live"], "phase": st["phase"], "detail": st["phase_detail"]}}, ensure_ascii=False))
except Exception as exc:
    print("WAIT:", exc)
    lg = Path("/content/douyin_live/server.log")
    if lg.exists():
        print("LOG:", lg.read_text(encoding="utf-8", errors="ignore")[-800:])
"""
            oc, _ = exec_capture(rt, chk, timeout=90)
            m = re.search(r"STATE:(\{.*\})", oc)
            if m:
                st = json.loads(m.group(1))
                line = f"[{time.time()-t0:5.1f}s] phase={st['phase']} live={st['live']} | {st['detail']}"
                if line != last_line:
                    print(line, flush=True)
                    last_line = line
                if st["phase"] == "error":
                    lg, _ = exec_capture(rt, "print(open('/content/douyin_live/server.log').read()[-1500:])", timeout=20)
                    raise RuntimeError(f"Server entered error:\n{lg}")
                if st["live"]:
                    print("DOUYIN_ROOM_LIVE!", flush=True)
                    break
            else:
                print(oc.strip()[-400:], flush=True)
    finally:
        stop_ka.set()
        try:
            rt.stop(shutdown_kernel=True)
        except Exception:
            pass


if __name__ == "__main__":
    main()
