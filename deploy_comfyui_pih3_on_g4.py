# -*- coding: utf-8 -*-
"""Deploy ComfyUI v0.46.0 + ComfyUI-piFlow v1.4.3 + Spark-H3 SM120 + pi-H3 1.5 DWD on Colab G4 (Port 8188 -> https://mcp-mac.id96.vip)."""
from __future__ import annotations

import base64
import json
import threading
import time
from pathlib import Path

from colab_cli.common import state
from colab_cli.runtime import ColabRuntime

PROJ_DIR = Path(__file__).resolve().parent
WF_DIR = PROJ_DIR / "comfyui_workflows"
ANCHOR_PNG = PROJ_DIR / "assets" / "streamer_anchor.png"

REMOTE_SETUP = r"""
import json, os, shutil, subprocess, sys, time, urllib.request
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

os.environ["HF_XET_HIGH_PERFORMANCE"] = "1"
os.environ["HF_XET_CHUNK_CACHE_SIZE_BYTES"] = "0"

# 1. Stop previous Douyin Live Room & Ollama to free 95 GiB VRAM, and clean old HF/Ollama caches for 150+ GB free SSD
subprocess.run("pkill -f 'uvicorn server:app' || true", shell=True)
subprocess.run("pkill -f 'ollama serve' || true", shell=True)
subprocess.run("pkill -f 'ComfyUI/main.py' || true", shell=True)
time.sleep(1.5)

for d in ("/root/.cache/huggingface", "/root/.ollama", "/dev/shm/douyin_live_ram"):
    if Path(d).exists():
        shutil.rmtree(d, ignore_errors=True)
print("STEP1_FREE_DISK_GB:", round(shutil.disk_usage("/").free / 1e9, 1), flush=True)

# 2. Clone ComfyUI v0.46.0 + ComfyUI-piFlow + Spark-H3 SM120 CU130
comfy = Path("/content/ComfyUI")
if not (comfy / "main.py").is_file():
    subprocess.run(
        ["git", "clone", "--branch", "v0.46.0", "--depth", "1", "https://github.com/comfyanonymous/ComfyUI.git", str(comfy)],
        check=True,
    )

skip = {"torch", "torchvision", "torchaudio", "triton", "comfy-kitchen"}
kept = []
for raw in (comfy / "requirements.txt").read_text(encoding="utf-8").splitlines():
    s = raw.strip()
    if not s or s.startswith("#"):
        continue
    pkg = s.split("=")[0].split("<")[0].split(">")[0].split("[")[0].strip().lower().replace("_", "-")
    if pkg not in skip:
        kept.append(s)
req_tmp = Path("/tmp/comfy_req_clean.txt")
req_tmp.write_text("\n".join(kept) + "\n", encoding="utf-8")
subprocess.run([sys.executable, "-m", "pip", "install", "-q", "-r", str(req_tmp)], check=True)

# Install prebuilt comfy-kitchen wheel (needed for int8_convrot & nvfp4_awq)
rc_ck = subprocess.run(
    [sys.executable, "-m", "pip", "install", "-q", "--only-binary=:all:", "--no-deps", "comfy-kitchen==0.2.39"],
    check=False,
)
if rc_ck.returncode != 0:
    subprocess.run([sys.executable, "-m", "pip", "install", "-q", "--only-binary=:all:", "--no-deps", "comfy-kitchen"], check=True)

cn_dir = comfy / "custom_nodes"
cn_dir.mkdir(parents=True, exist_ok=True)
if not (cn_dir / "ComfyUI-piFlow").is_dir():
    subprocess.run(["git", "clone", "--depth", "1", "https://github.com/Lakonik/ComfyUI-piFlow.git", str(cn_dir / "ComfyUI-piFlow")], check=True)
else:
    subprocess.run(["git", "-C", str(cn_dir / "ComfyUI-piFlow"), "pull"], check=False)

if not (cn_dir / "ComfyUI-Spark-H3").is_dir():
    zip_p = Path("/tmp/spark_sm120.zip")
    urllib.request.urlretrieve(
        "https://github.com/zechengtang/Spark-H3/releases/download/comfyui-v0.2.0/ComfyUI-Spark-H3-0.2.0-linux-x86_64-sm120-cu130.zip",
        str(zip_p),
    )
    subprocess.run(["unzip", "-q", "-o", str(zip_p), "-d", str(cn_dir)], check=True)
    subprocess.run([sys.executable, str(cn_dir / "ComfyUI-Spark-H3" / "install.py")], cwd=str(cn_dir), check=True)
print("STEP2_COMFY_AND_PLUGINS_READY!", flush=True)
"""

REMOTE_MODELS_AND_START = r"""
import json, os, shutil, subprocess, sys, time, urllib.request
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from huggingface_hub import hf_hub_download

os.environ["HF_XET_HIGH_PERFORMANCE"] = "1"
os.environ["HF_XET_CHUNK_CACHE_SIZE_BYTES"] = "0"
comfy = Path("/content/ComfyUI")

MODELS = [
    ("Comfy-Org/MiniMax-H3", "diffusion_models/minimax_h3_fl2va_pruned_int8_convrot.safetensors", "diffusion_models"),
    ("Comfy-Org/MiniMax-H3", "text_encoders/qwen3vl_32b_minimax_h3_nvfp4_awq.safetensors", "text_encoders"),
    ("Comfy-Org/MiniMax-H3", "vae/minimax_h3_video_vae_int8_convrot.safetensors", "vae"),
    ("Comfy-Org/MiniMax-H3", "vae/minimax_h3_audio_vae_fp32.safetensors", "vae"),
    ("Lakonik/pi-H3", "pi_h3_1_5_2step_dwd_adapter_int8_convrot.safetensors", "loras"),
    ("Lakonik/pi-H3", "pi_h3_1_5_4step_dwd_adapter_int8_convrot.safetensors", "loras"),
]

def dl_one(item):
    repo, fname, cat = item
    dst_dir = comfy / "models" / cat
    dst_dir.mkdir(parents=True, exist_ok=True)
    target = dst_dir / Path(fname).name
    if target.is_file() and target.stat().st_size > 10_000_000:
        print(f"SKIP_EXISTING: {target.name} ({target.stat().st_size/1e9:.2f} GB)", flush=True)
        return
    t0 = time.perf_counter()
    print(f"START_DL: {target.name} ...", flush=True)
    p = Path(hf_hub_download(repo_id=repo, filename=fname, local_dir=str(dst_dir / "_dl")))
    if target.exists() or target.is_symlink():
        target.unlink()
    shutil.move(str(p), str(target))
    shutil.rmtree(dst_dir / "_dl" / ".cache", ignore_errors=True)
    print(f"DONE_DL: {target.name} ({target.stat().st_size/1e9:.2f} GB) in {time.perf_counter()-t0:.1f}s", flush=True)

with ThreadPoolExecutor(max_workers=3) as pool:
    futs = [pool.submit(dl_one, it) for it in MODELS]
    for f in as_completed(futs):
        f.result()

shutil.rmtree("/root/.cache/huggingface", ignore_errors=True)
print("ALL_6_MODELS_READY! FREE_DISK_GB:", round(shutil.disk_usage("/").free / 1e9, 1), flush=True)

# Start ComfyUI on port 8188 (connected directly to https://mcp-mac.id96.vip!)
log_f = Path("/content/comfyui_pih3.log")
with open(log_f, "w", encoding="utf-8") as fp:
    proc = subprocess.Popen(
        [sys.executable, "main.py", "--listen", "0.0.0.0", "--port", "8188"],
        cwd=str(comfy),
        stdout=fp,
        stderr=subprocess.STDOUT,
        start_new_session=True,
    )
print("COMFY_PID=", proc.pid, flush=True)
"""


def exec_stream(rt: ColabRuntime, code: str, timeout: int = 600) -> str:
    parts: list[str] = []
    for m in rt.execute_code(code, timeout=timeout):
        ot = m.get("output_type")
        if ot == "stream":
            t = m.get("text", "")
            parts.append(t)
            print(t, end="", flush=True)
        elif ot == "error":
            err = f"ERROR: {m.get('ename')}: {m.get('evalue')}\n" + "\n".join((m.get("traceback") or [])[-8:])
            print(err, flush=True)
            raise RuntimeError(err)
    return "".join(parts)


def main() -> None:
    assignments = state.client.list_assignments()
    target = next((a for a in assignments if a.accelerator.value == "G4"), assignments[0])
    ep = target.endpoint
    print(f"🚀 Setting up ComfyUI + pi-H3 1.5 DWD SM120 on {ep}...", flush=True)

    stop_ka = threading.Event()

    def _ka() -> None:
        while not stop_ka.wait(25.0):
            try:
                state.client.keep_alive_assignment(ep)
            except Exception:
                pass

    threading.Thread(target=_ka, daemon=True).start()
    rt = ColabRuntime(target.runtime_proxy_info.url, target.runtime_proxy_info.token)
    try:
        exec_stream(rt, REMOTE_SETUP, timeout=420)

        # Upload xiaoya_anchor.png + both workflow JSONs into ComfyUI input & user workflows
        img_b64 = base64.b64encode(ANCHOR_PNG.read_bytes()).decode("ascii")
        wf1_b64 = base64.b64encode((WF_DIR / "01_piH3_1.5_DWD_小雅首尾帧说话_SM120极速工作流.json").read_bytes()).decode("ascii")
        wf2_b64 = base64.b64encode((WF_DIR / "02_piH3_1.5_DWD_官方原版文生音视频_SM120工作流.json").read_bytes()).decode("ascii")
        seed_assets = f"""
import base64
from pathlib import Path
in_d = Path('/content/ComfyUI/input')
in_d.mkdir(parents=True, exist_ok=True)
raw_im = base64.b64decode({img_b64!r})
(in_d / 'xiaoya_anchor.png').write_bytes(raw_im)
(in_d / 'example.png').write_bytes(raw_im)
wf_d = Path('/content/ComfyUI/user/default/workflows')
wf_d.mkdir(parents=True, exist_ok=True)
(wf_d / '01_piH3_1.5_DWD_小雅首尾帧说话_SM120极速工作流.json').write_bytes(base64.b64decode({wf1_b64!r}))
(wf_d / '02_piH3_1.5_DWD_官方原版文生音视频_SM120工作流.json').write_bytes(base64.b64decode({wf2_b64!r}))
print('ASSETS_AND_WORKFLOWS_STAGED_OK', flush=True)
"""
        exec_stream(rt, seed_assets, timeout=60)
        exec_stream(rt, REMOTE_MODELS_AND_START, timeout=600)

        # Poll /object_info until ComfyUI HTTP API is live and verify all required nodes!
        verify_code = r"""
import json, time, urllib.request
from pathlib import Path
opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))
for _ in range(45):
    time.sleep(2.0)
    try:
        raw = opener.open("http://127.0.0.1:8188/object_info", timeout=8).read().decode("utf-8")
        obj = json.loads(raw)
        req_nodes = [
            "UNETLoader", "CLIPLoader", "VAELoader", "MiniMaxH3ImageToVideo",
            "pi-Flow Scheduler", "DWD Decode", "MiniMaxH3SparkAttentionSM120", "ResolutionSelector"
        ]
        missing = [n for n in req_nodes if n not in obj]
        print("MISSING_NODES:", missing, flush=True)
        rs = obj.get("ResolutionSelector", {}).get("input", {}).get("required", {}).get("aspect_ratio", [])
        print("RESOLUTION_RATIOS:", rs, flush=True)
        print("COMFYUI_PIH3_READY!", flush=True)
        break
    except Exception:
        pass
else:
    print("TAIL_LOG:\n", Path("/content/comfyui_pih3.log").read_text()[-2500:], flush=True)
    raise RuntimeError("ComfyUI failed to become ready in 90s")
"""
        exec_stream(rt, verify_code, timeout=150)
    finally:
        stop_ka.set()
        try:
            rt.stop(shutdown_kernel=True)
        except Exception:
            pass


if __name__ == "__main__":
    main()
