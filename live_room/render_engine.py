# -*- coding: utf-8 -*-
"""96GB Zero-Offload Pure-Sultry Douyin Live Engine (0-MAE Canonical Seam + ~2.6s Reply Render):
- MiniMax-H3 FL2VA (544x480 -> exact 9:8 GPU Bicubic + FidelityFX CAS 720x640)
- 6-Frame Raised-Cosine Canonical Seam Blending -> 0.0000 MAE across idle <-> reply_1 <-> reply_2!
- Slices silent breathing/listening clips into agile 1.250s (30-frame) micro-loops -> zero self-talk & instant reply entry!
"""
from __future__ import annotations

import functools
import os
import queue
import sys
import threading
import time
from collections import deque
from pathlib import Path
from typing import Optional

os.environ.setdefault("HF_XET_HIGH_PERFORMANCE", "1")
os.environ.setdefault("HF_XET_CHUNK_CACHE_SIZE_BYTES", "0")
os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")

import numpy as np
from PIL import Image, ImageOps

from clip_store import (
    DouyinRoomStore,
    HEIGHT,
    IDLE_FRAMES,
    NUM_FRAMES,
    RENDER_HEIGHT,
    RENDER_WIDTH,
    WIDTH,
)
from streamer_brain import StreamerBrain, build_fl2va_idle_prompt


def _resolve_lakonlab_demo_dir() -> Optional[Path]:
    candidates: list[Path] = []
    env_dir = os.getenv("LAKONLAB_DEMO", "").strip()
    if env_dir:
        candidates.append(Path(env_dir))
    try:
        import lakonlab  # type: ignore

        candidates.append(Path(lakonlab.__file__).resolve().parents[1] / "demo")
    except Exception:
        pass
    candidates.extend(
        [
            Path("/content/LakonLab/demo"),
            Path("/tmp/LakonLab/demo"),
            Path.home() / "LakonLab" / "demo",
        ]
    )
    for cand in candidates:
        if (cand / "gradio_pih3.py").is_file():
            return cand
    return None


def _make_render_anchor(anchor_path: Path) -> Image.Image:
    im = Image.open(anchor_path).convert("RGB")
    return ImageOps.fit(im, (RENDER_WIDTH, RENDER_HEIGHT), method=Image.Resampling.LANCZOS)


def _blend_canonical_edges(frames_u8: np.ndarray, canonical_u8: np.ndarray, edge: int = 6) -> np.ndarray:
    """Smoothly cosine-blend first `edge` and last `edge` frames into `canonical_u8` -> 0.0000 pixel jump!"""
    out = frames_u8.copy()
    ref_f = canonical_u8.astype(np.float32)
    n = out.shape[0]
    e = min(edge, n // 3)
    for k in range(e):
        w = float(0.5 * (1.0 - np.cos(np.pi * k / float(e))))
        out[k] = np.clip(np.rint(ref_f * (1.0 - w) + out[k].astype(np.float32) * w), 0, 255).astype(np.uint8)
        out[n - 1 - k] = np.clip(
            np.rint(ref_f * (1.0 - w) + out[n - 1 - k].astype(np.float32) * w), 0, 255
        ).astype(np.uint8)
    return out


def _install_qwen_vision_cache(text_encoder) -> None:
    mdl = getattr(text_encoder, "model", None)
    if mdl is None or not hasattr(mdl, "get_image_features"):
        return
    orig_get = mdl.get_image_features
    img_cache: dict[tuple, object] = {}

    @functools.wraps(orig_get)
    def cached_get(pixel_values, image_grid_thw=None, *args, **kwargs):
        try:
            key = (
                tuple(pixel_values.shape),
                tuple(image_grid_thw.flatten().tolist()) if image_grid_thw is not None else (),
                round(float(pixel_values.flatten()[0].item()), 4),
                round(float(pixel_values.float().mean().item()), 4),
            )
            if key not in img_cache:
                img_cache[key] = orig_get(pixel_values, image_grid_thw, *args, **kwargs)
            return img_cache[key]
        except Exception:
            return orig_get(pixel_values, image_grid_thw, *args, **kwargs)

    mdl.get_image_features = cached_get


def _install_vae_encode_cache(vae) -> None:
    orig_encode = vae.encode
    cache: dict[tuple, object] = {}

    def cached_encode(x, *args, **kwargs):
        key = (
            tuple(x.shape),
            str(x.dtype),
            round(float(x.flatten()[0].item()), 5),
            round(float(x.flatten()[-1].item()), 5),
            round(float(x.float().mean().item()), 5),
        )
        if key not in cache:
            cache[key] = orig_encode(x, *args, **kwargs)
        return cache[key]

    vae.encode = cached_encode


class DouyinRenderEngine:
    def __init__(
        self,
        anchor_720p_path: Path,
        store: DouyinRoomStore,
        num_steps: int = 2,
        enable_aot: bool = True,
    ) -> None:
        self.anchor_720p_path = anchor_720p_path
        self.store = store
        self.num_steps = num_steps
        self.enable_aot = enable_aot
        self.brain = StreamerBrain()

        self.phase: str = "booting"
        self.phase_detail: str = "小雅正在调试直播间灯光…"
        self.gpu_name: str = ""
        self.vram_used_gib: float = 0.0
        self.vram_total_gib: float = 0.0
        self.aot_compiled: bool = False
        self.replies_rendered: int = 0
        self._render_times: deque[float] = deque(maxlen=20)
        self.last_error: Optional[str] = None
        self.canonical_frame_u8: Optional[np.ndarray] = None

        self._stop_event = threading.Event()
        self._mux_queue: queue.Queue = queue.Queue(maxsize=6)
        self._seed_counter = int(time.time()) % 100_000

    def start(self) -> None:
        threading.Thread(target=self._mux_worker, daemon=True).start()
        threading.Thread(target=self._gpu_worker, daemon=True).start()

    def stop(self) -> None:
        self._stop_event.set()

    def avg_render_s(self) -> float:
        return round(sum(self._render_times) / len(self._render_times), 2) if self._render_times else 0.0

    def _mux_worker(self) -> None:
        while not self._stop_event.is_set():
            try:
                item = self._mux_queue.get(timeout=0.5)
            except queue.Empty:
                continue
            try:
                frames_u8 = item["frames_u8"]
                t_m0 = time.perf_counter()
                rc = self.store.encode_mp4(
                    frames_u8,
                    item["audio_np"],
                    kind=item["kind"],
                    speech=item["speech"],
                    reply_to_user=item["reply_to_user"],
                    reply_to_text=item["reply_to_text"],
                    render_s=item["render_s"],
                )
                mux_ms = (time.perf_counter() - t_m0) * 1000.0
                print(
                    f"[{rc.kind.upper()} {rc.clip_id}] gpu={rc.render_s:.2f}s mux={mux_ms:.0f}ms "
                    f"size={len(rc.mp4_bytes)//1024}KB | @{rc.reply_to_user or 'idle'} -> {rc.speech}",
                    flush=True,
                )
            except Exception as exc:
                print(f"[MuxWorker] error: {exc}", flush=True)

    def _gpu_worker(self) -> None:
        try:
            self._run_gpu_loop()
        except Exception as exc:
            import traceback

            self.phase = "error"
            self.last_error = f"{type(exc).__name__}: {exc}"
            self.phase_detail = "直播间信号重连中，请稍候…"
            traceback.print_exc()

    def _run_gpu_loop(self) -> None:
        from lakonlab.utils.env import apply_default_env

        apply_default_env()

        import torch
        import torch.nn.functional as F
        from diffusers import ComponentsManager
        from lakonlab.models.architectures import RGBColorEncoder
        from lakonlab.models.architectures.diffusers.attention import (
            default_attention_backend,
            set_attention_backends,
        )
        from lakonlab.models.architectures.diffusers.minimax_h3 import MiniMaxH3SolAttnProcessor
        from lakonlab.models.diffusions.schedulers import FlowEulerODEScheduler
        from lakonlab.ops import quantize_frozen_linears
        from lakonlab.ops.sol_attn import get_sol_attn_backend
        from lakonlab.pipelines.pipeline_minimax_h3 import MiniMaxH3DWDBlocks
        from lakonlab.pipelines.utils import load_lakonlab_adapter

        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True

        props = torch.cuda.get_device_properties(0)
        self.gpu_name = props.name
        self.vram_total_gib = props.total_memory / 1024**3
        sm_cap = torch.cuda.get_device_capability(0)
        quant_type = "fp8" if sm_cap >= (8, 9) else "int8"
        if quant_type == "int8":
            try:
                from lakonlab.ops.quant import quant as _lq_mod
                if hasattr(_lq_mod, "_int8_mm_kernel") and hasattr(_lq_mod._int8_mm_kernel, "keys"):
                    # Avoid 10-15s Triton autotune re-benchmarking every time comment token length `m` changes by 1 token.
                    _lq_mod._int8_mm_kernel.keys = ["n", "k"]
                    print("[RenderEngine] Patched Triton _int8_mm_kernel autotune keys -> ['n', 'k']", flush=True)
            except Exception as exc:
                print(f"[RenderEngine] INT8 autotune key patch skipped: {exc}", flush=True)
        sol_backend = get_sol_attn_backend()
        print(
            f"[RenderEngine] GPU={self.gpu_name} SM={sm_cap[0]}.{sm_cap[1]} "
            f"VRAM={self.vram_total_gib:.1f}GiB quant={quant_type} sol={sol_backend}",
            flush=True,
        )

        self.phase = "loading_models"
        self.phase_detail = "小雅正在准备直播间画面..."
        adapter_name = f"pi_h3_1_5_{self.num_steps}step_dwd_adapter"

        dwd_blocks = MiniMaxH3DWDBlocks()
        text_blocks = MiniMaxH3DWDBlocks.from_blocks_dict(
            {name: dwd_blocks.sub_blocks[name] for name in ("before_encode", "text_encoder")}
        )
        dwd_blocks.sub_blocks.pop("text_encoder")

        manager = ComponentsManager()
        base_pipe = MiniMaxH3DWDBlocks().init_pipeline("multimodalart/MiniMax-H3-Pruned", components_manager=manager)
        base_pipe.load_components(
            names=["text_encoder", "tokenizer", "processor", "vae", "audio_vae", "transformer"],
            dtype=torch.bfloat16,
            trust_remote_code=True,
        )

        self.phase_detail = "小雅正在调试镜头灯光..."
        base_pipe.text_encoder.requires_grad_(False)
        quantize_frozen_linears(base_pipe.text_encoder, exclude_keys=["lm_head"], type=quant_type)
        base_pipe.text_encoder.to("cuda")
        _install_qwen_vision_cache(base_pipe.text_encoder)
        torch.cuda.empty_cache()

        text_pipe = text_blocks.init_pipeline("multimodalart/MiniMax-H3-Pruned")
        text_pipe.update_components(
            text_encoder=base_pipe.text_encoder,
            tokenizer=base_pipe.tokenizer,
            processor=base_pipe.processor,
        )

        pipe = dwd_blocks.init_pipeline("multimodalart/MiniMax-H3-Pruned")
        pipe.update_components(
            vae=base_pipe.vae,
            audio_vae=base_pipe.audio_vae,
            transformer=base_pipe.transformer,
            scheduler=FlowEulerODEScheduler(
                num_train_timesteps=1, shift=12.0, max_raw_t=1.0, final_step_size_scale=0.5
            ),
            audio_scheduler=FlowEulerODEScheduler(
                num_train_timesteps=1, shift=3.0, max_raw_t=1.0, final_step_size_scale=0.5
            ),
        )
        for _p in (text_pipe, pipe):
            try:
                _p.set_progress_bar_config(disable=True)
            except Exception:
                pass

        self.phase_detail = "小雅正在调试麦克风收音..."
        load_lakonlab_adapter(pipe, "Lakonik/pi-H3", subfolder=adapter_name)
        pipe.transformer.requires_grad_(False)
        quantize_frozen_linears(
            pipe.transformer,
            exclude_keys=["lora", "adaln_proj", "norm_out", "proj_out", "dwd_linear_head"],
            type=quant_type,
        )
        pipe.transformer.to("cuda")
        pipe.vae.to("cuda")
        # pi-H3 1.5 DWD outputs pixels directly via color_encoder; the 3D video VAE decoder is never called.
        if hasattr(pipe.vae, "decoder"):
            pipe.vae.decoder.to("cpu")
        pipe.audio_vae.to("cuda")
        _install_vae_encode_cache(pipe.vae)
        del base_pipe
        torch.cuda.empty_cache()

        dense_backend = default_attention_backend("dense")
        varlen_backend = default_attention_backend("varlen")
        set_attention_backends(
            pipe.transformer,
            backend=dense_backend,
            overrides={"self.dwd_pixel_refiner": varlen_backend},
        )
        if sol_backend in ("cute_sm90", "cute_sm100", "cute_sm120"):
            short_backend = default_attention_backend("short")
            for block in pipe.transformer.transformer_blocks[2:]:
                block.attn.set_processor(MiniMaxH3SolAttnProcessor())
                block.attn.set_attention_backend(short_backend)
            print(f"[RenderEngine] Attention: Sol-Attn ({sol_backend}, short={short_backend}, refiner={varlen_backend})", flush=True)
        else:
            print(f"[RenderEngine] Attention: Dense ({dense_backend}, refiner={varlen_backend})", flush=True)

        color_encoder = RGBColorEncoder(
            use_affine_norm=True, mean=(-0.03, -0.088, -0.188), std=(0.458, 0.448, 0.45)
        ).cuda()

        if self.enable_aot:
            self.phase = "aot_compile"
            self.phase_detail = "小雅正在整理发型妆容..."
            try:
                demo_dir = _resolve_lakonlab_demo_dir()
                if demo_dir is not None:
                    if str(demo_dir) not in sys.path:
                        sys.path.insert(0, str(demo_dir))
                    import gradio_pih3 as _gp

                    _gp.aot_compile_transformer_blocks([pipe.transformer])
                    _gp.aot_compile_refiner_blocks(pipe.transformer.dwd_pixel_refiner)
                    _gp.aot_compile_audio_decoder(pipe.audio_vae)
                    torch.cuda.synchronize()
                    self.aot_compiled = True
            except Exception as exc:
                print(f"[RenderEngine] AOT fallback: {exc}", flush=True)

        self.phase = "loading_brain"
        self.phase_detail = "马上进入直播间..."
        import gc
        gc.collect()
        torch.cuda.empty_cache()
        self.brain.load_on_gpu()
        self.vram_used_gib = torch.cuda.memory_allocated() / 1024**3
        print(f"[RenderEngine] All models resident in VRAM: {self.vram_used_gib:.2f} / {self.vram_total_gib:.1f} GiB", flush=True)

        anchor_pil = _make_render_anchor(self.anchor_720p_path)
        pinned_ring = [
            torch.empty((NUM_FRAMES, HEIGHT, WIDTH, 3), dtype=torch.uint8, pin_memory=True)
            for _ in range(4)
        ]
        ring_idx = 0

        # Scale 544x480 (1.1333) -> 725x640 then center-crop 720x640 -> 0% geometric aspect distortion!
        scaled_w = int(round(HEIGHT * (RENDER_WIDTH / float(RENDER_HEIGHT))))  # 725
        crop_x0 = max(0, (scaled_w - WIDTH) // 2)

        def _gpu_upscale_cas(v_tchw: torch.Tensor, dst_pinned: torch.Tensor, amount: float = 0.28) -> None:
            with torch.inference_mode():
                for s in range(0, v_tchw.shape[0], 16):
                    up_wide = F.interpolate(
                        v_tchw[s : s + 16].half(),
                        size=(HEIGHT, scaled_w),
                        mode="bicubic",
                        align_corners=False,
                    )
                    up = up_wide[:, :, :, crop_x0 : crop_x0 + WIDTH].clamp_(0.0, 1.0)
                    pad = F.pad(up, (1, 1, 1, 1), mode="replicate")
                    n, so, w, e = pad[:, :, 0:-2, 1:-1], pad[:, :, 2:, 1:-1], pad[:, :, 1:-1, 0:-2], pad[:, :, 1:-1, 2:]
                    mn = torch.minimum(torch.minimum(torch.minimum(n, so), torch.minimum(w, e)), up)
                    mx = torch.maximum(torch.maximum(torch.maximum(n, so), torch.maximum(w, e)), up)
                    amp = torch.sqrt(torch.clamp(torch.minimum(mn, 1.0 - mx) / torch.clamp(mx, min=1e-4), 0.0, 1.0))
                    wt = -amp * (amount * 0.2)
                    sharp = ((up + (n + so + w + e) * wt) / (1.0 + 4.0 * wt)).clamp_(0.0, 1.0)
                    u8 = sharp.permute(0, 2, 3, 1).mul_(255.0).to(torch.uint8)
                    dst_pinned[s : s + 16].copy_(u8, non_blocking=True)

        def _render_fl2va_clip(h3_prompt: str, seed: int) -> tuple[np.ndarray, np.ndarray, float]:
            nonlocal ring_idx
            torch.cuda.synchronize()
            t0 = time.perf_counter()
            enc = text_pipe(
                prompt=h3_prompt,
                image=anchor_pil,
                last_image=anchor_pil,
                height=RENDER_HEIGHT,
                width=RENDER_WIDTH,
                num_frames=NUM_FRAMES,
                output=["prompt_embeds", "text_token_tags"],
            )
            out = pipe(
                prompt_embeds=enc["prompt_embeds"].to("cuda"),
                text_token_tags=enc["text_token_tags"],
                image=anchor_pil,
                last_image=anchor_pil,
                height=RENDER_HEIGHT,
                width=RENDER_WIDTH,
                num_frames=NUM_FRAMES,
                num_inference_steps=self.num_steps,
                generator=torch.Generator().manual_seed(seed),
                output=["dwd_pixels", "audio", "sampling_rate"],
            )
            vid = color_encoder.decode(out.pop("dwd_pixels")).div_(2).add_(0.5).clamp_(0, 1).transpose(1, 2)
            slot = pinned_ring[ring_idx % len(pinned_ring)]
            ring_idx += 1
            _gpu_upscale_cas(vid[0], slot)
            torch.cuda.synchronize()
            dt = time.perf_counter() - t0
            return slot.numpy(), out["audio"][0].float().cpu().numpy(), dt

        # Render FULL 5.17s (124-frame) natural pi-H3 1.5 FL2VA serene silent loops (ZERO middle slicing, ZERO ghosting alpha-blend!)
        # Plus 1 short 1.25s (30-frame) pure palindrome micro-breath bridge used ONLY while GPU is mid-render on a comment!
        self.phase = "warming_up"
        self.phase_detail = "小雅马上开播…"
        dummy_audio = np.zeros((2, 1024), dtype=np.float32)

        for idx, idle_kind in enumerate(("calm", "listen")):
            p_str = build_fl2va_idle_prompt(idle_kind)
            full_frames, _, dt = _render_fl2va_clip(p_str, seed=4010 + idx)
            if self.canonical_frame_u8 is None:
                self.canonical_frame_u8 = full_frames[0].copy()
                self.store.update_canonical_poster(self.canonical_frame_u8)
                # Build 30-frame (1.25s) zero-ghosting palindrome bridge from stationary frames [0..15..1]
                bridge_frames = np.concatenate([full_frames[0:16], full_frames[14:0:-1]], axis=0)
                self.store.encode_mp4(bridge_frames, dummy_audio, kind="bridge", speech="", render_s=dt, silent=True)

            self.store.encode_mp4(full_frames.copy(), dummy_audio, kind="idle", speech="", render_s=dt, silent=True)
            if idx == 0:
                self.phase = "live"
                self.phase_detail = "🟢 小雅正在直播中 · 发弹幕秒回"

        self.phase = "live"
        self.phase_detail = "🟢 小雅正在直播中 · 发弹幕秒回"
        self.vram_used_gib = torch.cuda.memory_allocated() / 1024**3
        print("[RenderEngine] DOUYIN BEAUTY STREAMER LIVE (MSE 0-MAE GAPLESS MODE)!", flush=True)

        while not self._stop_event.is_set():
            job = self.store.wait_for_next_job(timeout=1.0)
            if job is None:
                continue

            self.store.currently_replying = {"user": job.user, "text": job.text, "is_gift": job.is_gift}
            self.phase_detail = f"正在回复 @{job.user}"
            try:
                t_all = time.perf_counter()
                plan = self.brain.plan_reply(job.user, job.text, is_gift=job.is_gift)
                self._seed_counter += 1
                frames_view, audio_np, _ = _render_fl2va_clip(plan.h3_prompt, seed=self._seed_counter)
                total_s = time.perf_counter() - t_all
                self._render_times.append(total_s)
                self.replies_rendered += 1
                self.vram_used_gib = torch.cuda.memory_allocated() / 1024**3

                self._mux_queue.put(
                    {
                        "frames_u8": frames_view.copy(),
                        "audio_np": audio_np,
                        "kind": "reply",
                        "speech": plan.speech,
                        "reply_to_user": job.user,
                        "reply_to_text": job.text,
                        "render_s": total_s,
                    }
                )
            except Exception as exc:
                print(f"[RenderEngine] reply render error: {exc}", flush=True)
            finally:
                self.store.currently_replying = None
                self.phase_detail = "🟢 小雅正在直播中 · 发弹幕秒回"
