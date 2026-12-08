# -*- coding: utf-8 -*-
"""小雅美女互动直播间：将本文件全部复制到 Colab G4（96GB）或 A100（80GB High-RAM）代码单元格运行。"""
from __future__ import annotations
import json
import os
import re
import shutil
import signal
import socket
import subprocess
import sys
import tarfile
import time
import urllib.request
from pathlib import Path

REPO_URL = "https://github.com/lufeihb1996/ai-douyin.git"
PORT = 8188
PUBLIC_URL = ""  # 默认临时 HTTPS 链接；固定隧道请填自己的域名并配置 CF_TUNNEL_TOKEN
USE_QWEN3_30B = True  # 最新版回复大脑；False 使用代码内的 Qwen2.5-7B 回退
KEEP_ALIVE_WATCHDOG = True
MAX_UPTIME_HOURS = 0.0  # 0 不主动停机；平台仍有运行时限制
BASE = Path("/content/ai-douyin")
LIVE_DIR = BASE / "live_room"
LAKON_DIR = Path("/content/LakonLab")
SRV_LOG = BASE / "server.log"
CF_LOG = BASE / "cloudflared.log"
OLLAMA_LOG = BASE / "ollama.log"
SERVER_PID = BASE / "server.pid"
CF_PID = BASE / "cloudflared.pid"
NO_PROXY_OPENER = urllib.request.build_opener(urllib.request.ProxyHandler({}))
os.environ["PYTHONUNBUFFERED"] = "1"
os.environ["HF_XET_HIGH_PERFORMANCE"] = "1"
os.environ["HF_XET_CHUNK_CACHE_SIZE_BYTES"] = "0"
os.environ["PYTORCH_CUDA_ALLOC_CONF"] = "expandable_segments:True"


def get_secret(name: str) -> str:
    val = os.getenv(name, "").strip()
    if val:
        return val
    try:
        from google.colab import userdata  # type: ignore

        s = userdata.get(name)
        if s and str(s).strip():
            os.environ[name] = str(s).strip()
            return str(s).strip()
    except Exception:
        pass
    return ""


def _inject_browser_wakelock_once() -> None:
    try:
        from IPython import get_ipython  # type: ignore
        from IPython.display import Javascript, display  # type: ignore

        if get_ipython() is None:
            return
        js = r"""
        (async () => {
          if (window.__cinemaWakeLockActive) return;
          window.__cinemaWakeLockActive = true;
          const acquire = async () => {
            try {
              if ('wakeLock' in navigator && document.visibilityState === 'visible') {
                window.__cinemaWakeLock = await navigator.wakeLock.request('screen');
              }
            } catch (e) {}
          };
          document.addEventListener('visibilitychange', acquire);
          await acquire();
        })();
        """
        display(Javascript(js))
    except Exception:
        pass


def _run(cmd: list[str], *, cwd: Path | None = None) -> None:
    print(">>", " ".join(cmd), flush=True)
    subprocess.run(cmd, cwd=str(cwd) if cwd else None, check=True)


def ensure_dependencies() -> None:
    subprocess.run(
        [sys.executable, "-m", "pip", "uninstall", "-y", "torchao"],
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
    )

    sm_major = int(
        subprocess.check_output(
            [sys.executable, "-c", "import torch; print(torch.cuda.get_device_capability(0)[0])"],
            text=True,
        ).strip()
    )
    need_cute_sol = sm_major >= 9

    probe_code = (
        "import lakonlab, av, fastapi, uvicorn; "
        "from lakonlab.ops.sol_attn import get_sol_attn_backend; "
        "b = get_sol_attn_backend(); print('SOL:', b)"
    )
    if need_cute_sol:
        probe_code += "; assert b in ('cute_sm90', 'cute_sm100', 'cute_sm120')"

    probe = subprocess.run([sys.executable, "-c", probe_code], capture_output=True, text=True)
    if probe.returncode == 0:
        print(f"✅ 推理加速环境已就绪（{probe.stdout.strip()}）", flush=True)
        return

    print(
        "📦 首次安装依赖（"
        + ("nvidia-cutlass-dsl[cu13] + LakonLab[sol]" if need_cute_sol else "A100 INT8 + LakonLab")
        + " + FastAPI）...",
        flush=True,
    )
    if not (LAKON_DIR / ".git").is_dir():
        _run(["git", "clone", "--depth", "1", "https://github.com/Lakonik/LakonLab.git", str(LAKON_DIR)])

    sp = LAKON_DIR / "setup.py"
    stxt = sp.read_text(encoding="utf-8")
    old_fn = "exec(compile(f.read(), version_file, 'exec'))\n    return locals()['__version__']"
    new_fn = "ns = {}\n        exec(compile(f.read(), version_file, 'exec'), ns)\n    return ns['__version__']"
    if old_fn in stxt:
        sp.write_text(stxt.replace(old_fn, new_fn), encoding="utf-8")

    _run([
        sys.executable, "-m", "pip", "install", "-q", "--disable-pip-version-check",
        "setuptools<74", "wheel", "hf-xet", "av", "fastapi", "uvicorn",
    ])

    mmcv_check = subprocess.run([sys.executable, "-c", "import mmcv"], capture_output=True)
    if mmcv_check.returncode != 0:
        mmcv_dir = Path("/tmp/mmcv_build")
        mmcv_dir.mkdir(parents=True, exist_ok=True)
        tgz = mmcv_dir / "mmcv-1.6.1.tar.gz"
        if not tgz.exists():
            with urllib.request.urlopen("https://pypi.org/pypi/mmcv/1.6.1/json", timeout=30) as resp:
                meta = json.loads(resp.read().decode("utf-8"))
            sdist_url = next(u["url"] for u in meta["urls"] if u["packagetype"] == "sdist")
            urllib.request.urlretrieve(sdist_url, str(tgz))
        src_dir = mmcv_dir / "mmcv-1.6.1"
        if not src_dir.exists():
            with tarfile.open(tgz, "r:gz") as tf:
                tf.extractall(mmcv_dir)
        ms = src_dir / "setup.py"
        mtxt = re.sub(
            r"def get_version\(\):.*?return locals\(\)\['__version__'\]",
            "def get_version():\n    return '1.6.1'",
            ms.read_text(encoding="utf-8"),
            flags=re.S,
        )
        ms.write_text(mtxt, encoding="utf-8")
        _run([sys.executable, "-m", "pip", "install", "-q", "--disable-pip-version-check", "--no-build-isolation", str(src_dir)])

    cuda_ver = subprocess.check_output(
        [sys.executable, "-c", "import torch; print(torch.version.cuda or '')"], text=True
    ).strip()
    if need_cute_sol:
        if cuda_ver.startswith("13."):
            _run([
                sys.executable, "-m", "pip", "install", "-q", "--disable-pip-version-check",
                "--no-build-isolation", "nvidia-cutlass-dsl[cu13]", "-e", f"{LAKON_DIR}[sol]",
            ])
        else:
            _run([
                sys.executable, "-m", "pip", "install", "-q", "--disable-pip-version-check",
                "--no-build-isolation", "-e", f"{LAKON_DIR}[sol]",
            ])
    else:
        _run([
            sys.executable, "-m", "pip", "install", "-q", "--disable-pip-version-check",
            "--no-build-isolation", "-e", str(LAKON_DIR),
        ])
        subprocess.run(
            [
                sys.executable, "-m", "pip", "install", "-q", "--disable-pip-version-check",
                "--only-binary=:all:", "sageattention",
            ],
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
        )

    subprocess.run(
        [sys.executable, "-m", "pip", "uninstall", "-y", "torchao"],
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
    )
    print("✅ 全部 GPU 推理依赖安装验证完成！", flush=True)


def ensure_cloudflared() -> str:
    binary = shutil.which("cloudflared")
    if binary:
        return binary
    local = Path("/usr/local/bin/cloudflared")
    if not local.is_file() or local.stat().st_size < 1024 * 1024:
        print("📥 下载 cloudflared...", flush=True)
        url = "https://github.com/cloudflare/cloudflared/releases/latest/download/cloudflared-linux-amd64"
        urllib.request.urlretrieve(url, str(local))
        local.chmod(0o755)
    return str(local)



def read_json(url: str, timeout: float = 8.0) -> dict:
    req = urllib.request.Request(url, headers={"User-Agent": "ai-douyin-colab"})
    opener = NO_PROXY_OPENER if url.startswith("http://127.0.0.1:") else urllib.request.build_opener()
    with opener.open(req, timeout=timeout) as response:
        return json.load(response)


def check_gpu() -> None:
    if not sys.platform.startswith("linux"):
        raise RuntimeError("这份脚本用于 Colab Linux GPU 单元格，请将全文复制到 Colab G4 或 A100（80GB）运行。")
    r = subprocess.run(["nvidia-smi", "--query-gpu=name,memory.total", "--format=csv,noheader,nounits"], capture_output=True, text=True, check=True)
    gpu = r.stdout.strip().splitlines()[0]
    print("GPU:", gpu, flush=True)
    if float(gpu.rsplit(",", 1)[-1].strip()) < 75 * 1024:
        raise RuntimeError("此模型常驻配置需要至少 80GB 显存，请选择 Colab G4（96GB）或 A100（80GB High-RAM）。")


def sync_repo() -> None:
    if (BASE / ".git").is_dir():
        _run(["git", "remote", "set-url", "origin", REPO_URL], cwd=BASE)
        _run(["git", "fetch", "origin", "main"], cwd=BASE)
        _run(["git", "merge", "--ff-only", "origin/main"], cwd=BASE)
    else:
        _run(["git", "clone", "--depth", "1", REPO_URL, str(BASE)])
    for relative in ("live_room/server.py", "live_room/web/index.html", "assets/streamer_anchor.png"):
        if not (BASE / relative).is_file():
            raise RuntimeError(f"项目下载不完整，缺少 {relative}")


def ensure_environment() -> None:
    if not shutil.which("ffmpeg") or not shutil.which("zstd"):
        _run(["apt-get", "update", "-qq"])
        _run(["apt-get", "install", "-y", "-qq", "ffmpeg", "zstd"])
    _run([sys.executable, "-m", "pip", "install", "-q", "--disable-pip-version-check", "-r", str(BASE / "requirements.txt")])
    ensure_dependencies()


def ensure_brain() -> None:
    if not USE_QWEN3_30B:
        print("回复大脑：Qwen2.5-7B 回退模式。", flush=True)
        return
    binary = shutil.which("ollama")
    if not binary:
        archive = Path("/tmp/ai-douyin-ollama-linux-amd64.tar.zst")
        print("安装官方 Ollama Linux 版…", flush=True)
        urllib.request.urlretrieve("https://ollama.com/download/ollama-linux-amd64.tar.zst", archive)
        _run(["tar", "--zstd", "-xf", str(archive), "-C", "/usr"])
        archive.unlink(missing_ok=True)
        binary = shutil.which("ollama")
        if not binary:
            raise RuntimeError("Ollama 安装后未找到可执行文件。")
    try:
        tags = read_json("http://127.0.0.1:11434/api/tags", timeout=3)
    except Exception:
        env = os.environ.copy()
        env.update({"OLLAMA_HOST": "127.0.0.1:11434", "OLLAMA_KEEP_ALIVE": "-1", "OLLAMA_FLASH_ATTENTION": "1", "OLLAMA_NUM_PARALLEL": "1"})
        with OLLAMA_LOG.open("a", encoding="utf-8") as log:
            proc = subprocess.Popen([binary, "serve"], env=env, stdout=log, stderr=subprocess.STDOUT, start_new_session=True)
        for _ in range(60):
            if proc.poll() is not None:
                raise RuntimeError("Ollama 启动失败：" + OLLAMA_LOG.read_text(errors="replace")[-2000:])
            try:
                tags = read_json("http://127.0.0.1:11434/api/tags", timeout=2)
                break
            except Exception:
                time.sleep(1)
        else:
            raise RuntimeError("等待 Ollama 超时，请检查 ollama.log。")
    if any(m.get("name", "").split(":")[0] == "xiaoya-30b" for m in tags.get("models", [])):
        print("已找到小雅 Qwen3-30B 回复大脑。", flush=True)
        return
    from huggingface_hub import hf_hub_download
    print("下载 Qwen3-30B-A3B-Instruct-2507 Q4_K_M 并导入 Ollama…", flush=True)
    staging = Path("/content/ai_douyin_brain_import")
    gguf = Path(hf_hub_download(repo_id="unsloth/Qwen3-30B-A3B-Instruct-2507-GGUF", filename="Qwen3-30B-A3B-Instruct-2507-Q4_K_M.gguf", local_dir=str(staging), token=False))
    modelfile = staging / "Modelfile"
    modelfile.write_text(f"FROM {gguf}\nPARAMETER num_ctx 2048\nPARAMETER temperature 0.78\nPARAMETER top_p 0.9\n", encoding="utf-8")
    env = os.environ.copy()
    env["OLLAMA_HOST"] = "127.0.0.1:11434"
    subprocess.run([binary, "create", "xiaoya-30b", "-f", str(modelfile)], env=env, check=True)
    if gguf.resolve().is_relative_to(staging.resolve()):
        gguf.unlink(missing_ok=True)
    print("小雅 Qwen3-30B 回复大脑准备完成。", flush=True)


def stop_previous_server() -> None:
    if not SERVER_PID.is_file():
        return
    try:
        pid = int(SERVER_PID.read_text().strip())
        pd = Path(f"/proc/{pid}")
        if b"uvicorn" not in (pd / "cmdline").read_bytes() or (pd / "cwd").resolve() != LIVE_DIR.resolve():
            return
        os.kill(pid, signal.SIGTERM)
        for _ in range(50):
            if not pd.exists():
                return
            time.sleep(0.1)
        if pd.exists() and (pd / "cwd").resolve() == LIVE_DIR.resolve():
            os.kill(pid, signal.SIGKILL)
            time.sleep(0.5)
    except (OSError, ValueError):
        pass


def launch_server() -> subprocess.Popen:
    stop_previous_server()
    with socket.socket() as probe:
        if probe.connect_ex(("127.0.0.1", PORT)) == 0:
            raise RuntimeError(f"端口 {PORT} 正被其他服务使用。请使用空闲运行时，或修改脚本 PORT。")
    env = os.environ.copy()
    env.update({"DOUYIN_LIVE_DIR": str(LIVE_DIR), "DOUYIN_ANCHOR": str(BASE / "assets" / "streamer_anchor.png"), "LAKONLAB_DEMO": str(LAKON_DIR / "demo")})
    if not USE_QWEN3_30B:
        env["DOUYIN_OLLAMA_URL"] = "http://127.0.0.1:1"
    with SRV_LOG.open("w", encoding="utf-8") as log:
        proc = subprocess.Popen([sys.executable, "-m", "uvicorn", "server:app", "--host", "0.0.0.0", "--port", str(PORT), "--log-level", "warning"], cwd=str(LIVE_DIR), env=env, stdout=log, stderr=subprocess.STDOUT, start_new_session=True)
    SERVER_PID.write_text(str(proc.pid), encoding="utf-8")
    return proc


def stop_previous_tunnel() -> None:
    if not CF_PID.is_file():
        return
    try:
        pid = int(CF_PID.read_text().strip())
        pd = Path(f"/proc/{pid}")
        if b"cloudflared" not in (pd / "cmdline").read_bytes():
            return
        os.kill(pid, signal.SIGTERM)
        for _ in range(30):
            if not pd.exists():
                return
            time.sleep(0.1)
        if pd.exists() and b"cloudflared" in (pd / "cmdline").read_bytes():
            os.kill(pid, signal.SIGKILL)
            time.sleep(0.3)
    except (OSError, ValueError):
        pass
    finally:
        CF_PID.unlink(missing_ok=True)


def launch_tunnel() -> tuple[subprocess.Popen, str]:
    stop_previous_tunnel()
    binary = ensure_cloudflared()
    token = get_secret("CF_TUNNEL_TOKEN") if PUBLIC_URL.strip() else ""
    if PUBLIC_URL.strip() and not token:
        raise RuntimeError("填写 PUBLIC_URL 后，请在 Colab Secrets 添加 CF_TUNNEL_TOKEN 并允许笔记本访问。留空 PUBLIC_URL 可使用临时链接。")
    cmd = [binary, "tunnel", "--no-autoupdate", "--protocol", "http2"]
    cmd += ["run", "--token", token] if token else ["--url", f"http://127.0.0.1:{PORT}"]
    with CF_LOG.open("w", encoding="utf-8") as log:
        proc = subprocess.Popen(cmd, stdout=log, stderr=subprocess.STDOUT, start_new_session=True)
    CF_PID.write_text(str(proc.pid), encoding="utf-8")
    for _ in range(40):
        if proc.poll() is not None:
            CF_PID.unlink(missing_ok=True)
            raise RuntimeError("隧道启动失败：" + CF_LOG.read_text(errors="replace")[-1500:])
        text = CF_LOG.read_text(errors="replace")
        if token and "Registered tunnel connection" in text:
            return proc, PUBLIC_URL.rstrip("/")
        m = re.search(r"https://[a-z0-9-]+\.trycloudflare\.com", text)
        if not token and m:
            return proc, m.group(0)
        time.sleep(1)
    proc.terminate()
    CF_PID.unlink(missing_ok=True)
    raise RuntimeError("等待隧道链接超时，请检查 cloudflared.log。")


def wait_ready(proc: subprocess.Popen, timeout: float = 2700) -> dict:
    started = time.monotonic()
    while time.monotonic() - started < timeout:
        if proc.poll() is not None:
            raise RuntimeError("直播服务退出：" + SRV_LOG.read_text(errors="replace")[-3000:])
        try:
            state = read_json(f"http://127.0.0.1:{PORT}/api/state?cid=colab", timeout=6)
        except Exception:
            time.sleep(8)
            continue
        if state.get("phase") == "error":
            raise RuntimeError("主播引擎启动出错：" + SRV_LOG.read_text(errors="replace")[-3000:])
        print(f"[{int(time.monotonic() - started)}s] {state.get('phase')} | {state.get('phase_detail', '')}", flush=True)
        if state.get("live"):
            return state
        time.sleep(12)
    raise RuntimeError("等待主播开播超时，请检查 /content/ai-douyin/server.log。")


def watchdog(proc: subprocess.Popen, tunnel: subprocess.Popen, url: str) -> None:
    if not KEEP_ALIVE_WATCHDOG:
        return
    _inject_browser_wakelock_once()
    print("单元格保持运行，每 30 秒检查服务；实际时长取决于 Colab 套餐和算力余额。", flush=True)
    started = time.monotonic()
    failures = restarts = 0
    while True:
        try:
            time.sleep(30)
            if MAX_UPTIME_HOURS > 0 and time.monotonic() - started >= MAX_UPTIME_HOURS * 3600:
                from google.colab import runtime
                runtime.unassign()
                return
            state = {}
            try:
                state = read_json(f"http://127.0.0.1:{PORT}/api/state?cid=colab", timeout=6)
                healthy = state.get("phase") != "error"
            except Exception:
                healthy = False
            failures = 0 if healthy else failures + 1
            if proc.poll() is not None or failures >= 4 or state.get("phase") == "error":
                if restarts >= 3:
                    raise RuntimeError("服务反复异常，已停止自动重试，请检查 server.log。")
                print("服务异常，重新启动小雅直播间…", flush=True)
                proc = launch_server()
                wait_ready(proc)
                failures = 0
                restarts += 1
            if tunnel.poll() is not None:
                tunnel, url = launch_tunnel()
                print("新的直播网址：", url, flush=True)
            print("直播巡检完成 |", url, flush=True)
        except KeyboardInterrupt:
            print("巡检已退出。结束 GPU 计费请在 Colab 菜单断开连接并删除运行时。", flush=True)
            return


def main() -> None:
    check_gpu()
    sync_repo()
    ensure_environment()
    ensure_brain()
    proc = launch_server()
    tunnel, url = launch_tunnel()
    print("小雅直播间网址：", url, flush=True)
    print("首次需要下载 H3、文本编码器、pi-H3 1.5 并准备待机画面，请等待。", flush=True)
    wait_ready(proc)
    print("小雅已开播！打开网址发送弹幕、点赞或虚拟礼物：", url, flush=True)
    watchdog(proc, tunnel, url)


if __name__ == "__main__":
    main()
