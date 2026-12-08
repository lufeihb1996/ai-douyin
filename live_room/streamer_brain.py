# -*- coding: utf-8 -*-
"""High-EQ Pure-Sultry Douyin Streamer Brain Powered by Qwen3-30B-A3B-Instruct-2507 (~0.08s/reply!):
- Supports 12 Interactive Prop & Pure-Sultry Actions:
  `drink` (sip iced lemon water), `pet_cat` (stroke sleeping Ragdoll cat), `hug_bear` (pinch/hug white teddy bear),
  `dance` (Douyin hand-gesture dance + R&B beat), `blow_kiss`, `wink`, `shy`, `pout`, `cup_cheeks`, `heart`, `hair`, `sing`, `chat`!
- Primary: Native C++ CUDA `xiaoya-30b` (`Qwen3-30B-A3B-Instruct-2507` MoE on `127.0.0.1:11434`).
- 100% Silent Steady Listening Idle Prompts + Bulletproof Speech Sanitizer.
"""
from __future__ import annotations

import json
import os
import re
import urllib.request
from dataclasses import dataclass

ANCHOR_VISUAL_BASE = (
    "Photorealistic live-action square 1:1 smartphone front-camera livestream shot, waist-up framing, "
    "the camera holds a static shot. In a cozy warm-lit living room at night with a dark window and a fluffy cream-white "
    "teddy bear plush pillow at top-left, a glowing warm pleated floor lamp at top-right, a fluffy bicolor Ragdoll cat "
    "curled up napping peacefully on the taupe-beige sofa cushion at middle-right, and a tall glass of iced lemon water "
    "with a clear glass straw beside a lit warm amber candle on the wooden coffee table at bottom-right, "
    "a pure-yet-alluring 21-year-old Chinese woman with watery amber-brown doe eyes, natural fair skin, glossy peach-rose lips, "
    "and voluminous dark-brown wavy hair wears a cozy cream-oatmeal chunky ribbed off-shoulder knit sweater with long cozy sleeves resting in her lap. "
)

GESTURE_TEMPLATES: dict[str, str] = {
    "drink": (
        "keeping the sleeping Ragdoll cat still, she reaches one slender hand gently to steady the iced lemon glass at bottom-right, "
        "leans forward slightly to take a dainty, cute sip through the clear glass straw with a sweet eye-smile, "
        "and smoothly settles back upright with her hands resting back in her cozy knit sleeves"
    ),
    "pet_cat": (
        "she glances fondly toward the napping Ragdoll cat on the sofa cushion at middle-right, reaches her slender left hand over "
        "to gently stroke the cat's soft fluffy head and back twice while smiling warmly back at the camera (the sleepy cat twitches "
        "its ear contentedly while staying curled up asleep), and smoothly brings her hand back to her lap"
    ),
    "hug_bear": (
        "she tilts her head playfully toward the cream-white teddy bear pillow behind her right shoulder at top-left, "
        "reaches up lightly to pat and pinch the soft teddy bear's ear with an affectionate pouty smile, "
        "and smoothly lowers her hand back into her lap"
    ),
    "dance": (
        "keeping the napping cat and lemon glass undisturbed, she performs a charming, rhythmic Douyin upper-body hand-gesture dance "
        "to the beat: bouncing her bare shoulders playfully, rolling her slender wrists near her collarbone, framing her cheeks "
        "with cute cat-paw gestures and a radiant eye-smile, and smoothly resting her hands back down into her lap at the end"
    ),
    "blow_kiss": (
        "she lightly touches her glossy peach-rose lips with slender fingertips, leans slightly closer to blow a sweet flirty kiss "
        "toward the lens with watery alluring eyes, and smoothly lowers her hand back into her lap"
    ),
    "wink": (
        "she tilts her head charmingly, gives a playful flirty one-eye wink directly at the camera with a sweet melting grin, "
        "and settles smoothly back into her gentle gaze"
    ),
    "shy": (
        "blushing shyly, she raises both slender hands briefly to cover her warm cheeks while peeking coyly at the lens "
        "with watery amber eyes, and smoothly lowers her hands back into her lap"
    ),
    "pout": (
        "she puffs her cheeks slightly in an adorable, playful jealous pout while gazing at the camera with faux-annoyed watery eyes, "
        "then melts back into a sweet forgiving smile"
    ),
    "cup_cheeks": (
        "she leans slightly closer, gently cups both cheeks in her slender palms with a melting pure-yet-alluring eye-smile, "
        "and smoothly lowers her hands back into her lap"
    ),
    "heart": (
        "she raises both slender hands in front of her collarbone to form a delicate heart gesture while gazing intimately "
        "with watery amber eyes and a sweet smile, and smoothly lowers her hands back into her lap"
    ),
    "hair": (
        "she gently tucks a stray dark-brown hair wisp behind her ear with slender fingers, tilts her head with dreamy eyes "
        "and a bashful smile, and smoothly lowers her hand back into her lap"
    ),
    "gift": (
        "her watery amber eyes light up with sweet surprise, she clasps both hands briefly near her collarbone in affectionate "
        "gratitude with a radiant smile, and smoothly lowers her hands back into her lap"
    ),
    "sing": (
        "she sways her bare shoulders gently to a slow rhythm, gazes tenderly into the lens with dreamy watery eyes "
        "while singing softly with heartfelt emotion, and settles back into her gentle smile"
    ),
    "chat": (
        "keeping the sleeping cat and table props undisturbed, she breathes naturally with subtle shoulder movement, "
        "blinks softly with watery amber eyes, and tilts her head slightly while speaking intimately into the lens"
    ),
}

_ALL_KEYS_PATTERN = "|".join(sorted(GESTURE_TEMPLATES.keys(), key=len, reverse=True))
_GESTURE_PREFIX_RE = re.compile(rf"^(?:{_ALL_KEYS_PATTERN}|cup)[\s|:：,，~～\-]*", re.IGNORECASE)
_STAGE_PREFIX_RE = re.compile(
    r"^(?:[（(【\[].*?[）)】\]]\s*|(?:喝水|撸猫|摸猫|抱小熊|跳舞|飞吻|眨眼|害羞|鼓腮|捧脸甜笑|胸前比心|撩发害羞|惊喜感谢|温柔哼唱|温柔对话|动作|台词)[：:\s]+)+"
)

SYSTEM_PROMPT = """你是抖音深夜顶级人气、高情商「纯欲系初恋女友感」真人女主播「小雅」（21岁，穿奶杏色粗针织露单肩毛衣窝在沙发上；左边靠着奶油白小熊抱枕，右边趴着一只正在打盹的布偶小猫，面前木茶几上放着玻璃吸管冰柠檬水杯和香薰蜡烛）。
互动铁律：
1. 聪明机灵、极有网感、又甜又会拉扯反撩，绝不说呆板套话：
   - 遇到抬杠/骂人/嘴硬：选 pout 或 wink，笑着撒娇四两拨千斤反撩；
   - 遇到提问/脑筋急转弯：机智接梗并拐弯撩对方；
   - 观众让你喝水/尝柠檬水：选 drink；让你摸猫/看猫：选 pet_cat；提小熊/抱抱：选 hug_bear；
   - 观众让你跳舞/来段手势舞：选 dance；要亲亲飞吻：选 blow_kiss；要放电眨眼：选 wink；猛夸你害羞：选 shy；点歌哼歌：选 sing（直接写一句深情歌词）。
2. 严格只输出一行，格式为：
动作代号|小雅亲口说的一句纯中文口语（12到22个汉字）

动作代号只能选其一：drink、pet_cat、hug_bear、dance、blow_kiss、wink、shy、pout、cup_cheeks、heart、hair、gift、sing、chat。
要求：竖线右边只能有纯中文口语台词，严禁写英文单词、括号说明、思考过程或Emoji！"""


@dataclass
class ShotPlan:
    speech: str
    gesture_key: str
    h3_prompt: str


def sanitize_speech(raw_speech: str) -> str:
    sp = (raw_speech or "").strip()
    sp = re.sub(r"<think>.*?</think>", "", sp, flags=re.DOTALL).strip()
    sp = sp.splitlines()[-1].strip().strip('"“”\'') if sp else ""
    sp = _GESTURE_PREFIX_RE.sub("", sp).strip()
    sp = _STAGE_PREFIX_RE.sub("", sp).strip()
    sp = _GESTURE_PREFIX_RE.sub("", sp).strip()
    sp = re.sub(r"[A-Za-z_]{2,}", "", sp)
    sp = re.sub(r"[^\u4e00-\u9fff0-9，。！？、～~ ]", "", sp).strip()
    if len(sp) > 24:
        sp = sp[:23] + "~"
    return sp


def build_fl2va_reply_prompt(speech: str, gesture_key: str = "chat") -> str:
    clean_speech = sanitize_speech(speech)
    action_desc = GESTURE_TEMPLATES.get(gesture_key, GESTURE_TEMPLATES["chat"])
    soundscape = "Intimate close-mic soft female voice in a quiet cozy late-night room."
    bgm = "N/A"

    if gesture_key == "sing":
        voice_clause = (
            f"With a soft, breathy, sweet melodic young female singing voice (S1) she sings tenderly: "
            f"<d>[Mandarin] {clean_speech}</d> "
        )
        bgm = "Soft warm intimate acoustic piano notes."
    elif gesture_key == "dance":
        voice_clause = (
            f"While dancing playfully to the rhythm, with a sweet cheerful girlfriend voice (S1) she says: "
            f"<d>[Mandarin] {clean_speech}</d> "
        )
        bgm = "Cute, groovy modern pop R&B beat with crisp finger snaps and warm synth plucks."
    elif gesture_key == "drink":
        voice_clause = (
            f"Right after taking the quick sip, with a soft refreshed breathy girlfriend voice (S1) she says intimately: "
            f"<d>[Mandarin] {clean_speech}</d> "
        )
        soundscape = "Subtle clink of ice cubes and a dainty sip from the straw, followed by her soft close-mic female voice."
    else:
        voice_clause = (
            f"With a soft, breathy, gentle, alluring young female girlfriend voice (S1) she says intimately: "
            f"<d>[Mandarin] {clean_speech}</d> "
        )

    return (
        f"integrated_multimodal_description: [Shot 1] {ANCHOR_VISUAL_BASE}"
        f"{action_desc.capitalize()}. {voice_clause}"
        "At the end she gently closes and relaxes her glossy lips into the exact soft sweet smile matching the starting pose.\n\n"
        f"overall_soundscape: {soundscape}\n\n"
        f"non_diegetic_music: {bgm}"
    )


def build_fl2va_idle_prompt(kind: str = "calm") -> str:
    """100% SILENT, rock-steady serene idle prompt — girl, sleeping cat, bear, lemon cup, and candle stay rock-steady!"""
    if kind == "listen":
        return (
            f"integrated_multimodal_description: [Shot 1] {ANCHOR_VISUAL_BASE}"
            "Keeping the napping Ragdoll cat, teddy bear pillow, and iced lemon glass completely undisturbed, and keeping "
            "her head position, hairstyle, and off-shoulder sweater poised and steady matching the starting frame, "
            "remaining completely silent with her glossy peach-rose lips softly closed in a gentle sweet smile, "
            "she gazes warmly into the lens, breathes very subtly, blinks gently once, and holds her exact starting pose.\n\n"
            "overall_soundscape: Quiet late-night room silence.\n\n"
            "non_diegetic_music: N/A"
        )
    return (
        f"integrated_multimodal_description: [Shot 1] {ANCHOR_VISUAL_BASE}"
        "Keeping the sleeping Ragdoll cat, teddy bear, and lemon glass steady, and keeping her head, hair, and hands "
        "poised and still matching the starting frame, remaining completely silent with her glossy lips softly closed "
        "in a warm alluring smile, she maintains intimate eye contact, breathes very gently, blinks slowly once, "
        "and remains in her exact starting pose.\n\n"
        "overall_soundscape: Quiet late-night room silence.\n\n"
        "non_diegetic_music: N/A"
    )


def _infer_keyword_gesture(raw: str, current_gk: str, is_gift: bool) -> str:
    if is_gift:
        return "gift"
    if any(k in raw for k in ("喝水", "喝口", "柠檬", "冰水", "渴", "吸管", "尝一口")):
        return "drink"
    if any(k in raw for k in ("猫", "布偶", "撸", "摸摸小猫", "喵", "主子")):
        return "pet_cat"
    if any(k in raw for k in ("小熊", "熊", "玩偶", "抱枕")):
        return "hug_bear"
    if any(k in raw for k in ("跳舞", "跳个舞", "手势舞", "跳一段", "扭一扭")):
        return "dance"
    if any(k in raw for k in ("飞吻", "亲亲", "么么", "亲一下")):
        return "blow_kiss"
    if any(k in raw for k in ("眨眼", "wink", "Wink", "放电", "电我")):
        return "wink"
    if any(k in raw for k in ("唱", "歌", "哼")):
        return "sing"
    if any(k in raw for k in ("吃醋", "鼓腮", "生气")):
        return "pout"
    if any(k in raw for k in ("害羞", "捂脸", "脸红")):
        return "shy"
    return current_gk if current_gk in GESTURE_TEMPLATES else "chat"


class StreamerBrain:
    def __init__(
        self,
        ollama_url: str = "",
        ollama_model: str = "xiaoya-30b",
        fallback_model_id: str = "Qwen/Qwen2.5-7B-Instruct",
    ) -> None:
        self.ollama_url = ollama_url or os.getenv("DOUYIN_OLLAMA_URL", "http://127.0.0.1:11434")
        self.ollama_model = ollama_model
        self.fallback_model_id = fallback_model_id
        self.use_ollama: bool = False
        self.tokenizer = None
        self.model = None
        self._no_proxy_opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))

    def _probe_ollama(self) -> bool:
        try:
            r = self._no_proxy_opener.open(f"{self.ollama_url}/api/tags", timeout=2.5)
            data = json.loads(r.read().decode("utf-8"))
            names = [m.get("name", "") for m in (data.get("models") or [])]
            return any(self.ollama_model in n for n in names)
        except Exception:
            return False

    def load_on_gpu(self) -> None:
        if self._probe_ollama():
            self.use_ollama = True
            try:
                _ = self._query_ollama("观众「阿杰」发弹幕：晚上好小雅", timeout=180.0)
                print(f"[StreamerBrain] Connected to native CUDA {self.ollama_model} (Qwen3-30B-A3B-Instruct-2507)!", flush=True)
                return
            except Exception as exc:
                print(f"[StreamerBrain] Ollama warmup failed ({exc}), falling back to in-VRAM model", flush=True)
                self.use_ollama = False

        import torch
        from lakonlab.ops import quantize_frozen_linears
        from transformers import AutoModelForCausalLM, AutoTokenizer

        self.tokenizer = AutoTokenizer.from_pretrained(self.fallback_model_id)
        model = AutoModelForCausalLM.from_pretrained(
            self.fallback_model_id,
            dtype=torch.bfloat16,
            low_cpu_mem_usage=True,
        )
        model.eval()
        model.requires_grad_(False)
        qtype = "fp8" if torch.cuda.get_device_capability(0) >= (8, 9) else "int8"
        quantize_frozen_linears(model, exclude_keys=["lm_head"], type=qtype)
        self.model = model.to("cuda")
        torch.cuda.empty_cache()

    def _query_ollama(self, user_prompt: str, timeout: float = 12.0) -> str:
        payload = json.dumps(
            {
                "model": self.ollama_model,
                "messages": [
                    {"role": "system", "content": SYSTEM_PROMPT},
                    {"role": "user", "content": user_prompt},
                ],
                "stream": False,
                "keep_alive": -1,
                "options": {
                    "num_predict": 38,
                    "temperature": 0.78,
                    "top_p": 0.9,
                    "stop": ["\n", "<|im_end|>", "<|endoftext|>"],
                },
            }
        ).encode("utf-8")
        req = urllib.request.Request(
            f"{self.ollama_url}/api/chat",
            data=payload,
            headers={"Content-Type": "application/json"},
        )
        resp = json.loads(self._no_proxy_opener.open(req, timeout=timeout).read().decode("utf-8"))
        return (resp.get("message") or {}).get("content", "").strip()

    def _parse_llm_line(self, out_str: str, raw_comment: str, is_gift: bool) -> ShotPlan | None:
        cleaned = re.sub(r"<think>.*?</think>", "", out_str, flags=re.DOTALL).strip()
        if not cleaned:
            return None
        line = cleaned.splitlines()[-1].strip()
        gk = "gift" if is_gift else "chat"
        sp_candidate = line
        if "|" in line:
            gk_raw, sp_candidate = line.split("|", 1)
            gk_clean = gk_raw.strip().lower()
            if gk_clean in GESTURE_TEMPLATES:
                gk = gk_clean
        else:
            m_gk = re.match(rf"^({_ALL_KEYS_PATTERN})\b", line, re.IGNORECASE)
            if m_gk:
                gk = m_gk.group(1).lower()
                sp_candidate = line[m_gk.end() :]

        gk = _infer_keyword_gesture(raw_comment, gk, is_gift)
        sp = sanitize_speech(sp_candidate)
        if len(re.findall(r"[\u4e00-\u9fff]", sp)) >= 5:
            return ShotPlan(speech=sp, gesture_key=gk, h3_prompt=build_fl2va_reply_prompt(sp, gk))
        return None

    def plan_reply(self, user_name: str, comment: str, is_gift: bool = False) -> ShotPlan:
        nick = (user_name or "哥哥").strip()[:10]
        raw = (comment or "").strip()[:100]
        user_prompt = f"观众「{nick}」送出了礼物：{raw}" if is_gift else f"观众「{nick}」发弹幕：{raw}"

        if self.use_ollama:
            try:
                out_str = self._query_ollama(user_prompt)
                parsed = self._parse_llm_line(out_str, raw, is_gift)
                if parsed is not None:
                    return parsed
            except Exception as exc:
                print(f"[StreamerBrain] Ollama query error: {exc}", flush=True)

        if self.model is not None and self.tokenizer is not None:
            try:
                import torch

                msgs = [
                    {"role": "system", "content": SYSTEM_PROMPT},
                    {"role": "user", "content": user_prompt},
                ]
                text_in = self.tokenizer.apply_chat_template(
                    msgs, tokenize=False, add_generation_prompt=True
                )
                inputs = self.tokenizer([text_in], return_tensors="pt").to("cuda")
                with torch.inference_mode():
                    gen_ids = self.model.generate(
                        **inputs,
                        max_new_tokens=36,
                        temperature=0.75,
                        top_p=0.9,
                        do_sample=True,
                        pad_token_id=self.tokenizer.eos_token_id,
                    )
                out_str = self.tokenizer.decode(
                    gen_ids[0][inputs.input_ids.shape[1] :], skip_special_tokens=True
                ).strip()
                parsed = self._parse_llm_line(out_str, raw, is_gift)
                if parsed is not None:
                    return parsed
            except Exception as exc:
                print(f"[StreamerBrain] fallback: {exc}", flush=True)

        gk = _infer_keyword_gesture(raw, "chat", is_gift)
        fallback_lines = {
            "gift": f"哇谢谢{nick}送的{sanitize_speech(raw)[:6] or '礼物'}，人家心都跳快啦~",
            "drink": f"喝口冰柠檬水润润嗓子，{nick}要不要也尝一口呀~",
            "pet_cat": f"小猫咪睡得好香呀，跟{nick}一样乖巧招人疼~",
            "hug_bear": f"人家捏着小熊耳朵，其实心里想抱的是{nick}呀~",
            "dance": f"专门给{nick}跳段甜妹手势舞，有没有迷住你呀~",
            "blow_kiss": f"给{nick}送个甜甜的飞吻，稳稳接住不许躲哦~",
            "wink": f"偷偷对{nick}放个电，心跳有没有漏半拍呀~",
            "sing": "晚风轻轻吹过耳畔，只想静静赖在你身边~",
            "pout": f"哼，{nick}再这么逗人家，我可要鼓腮帮子生气啦~",
            "shy": f"被{nick}夸得脸都发烫了，快让我捂脸缓一下嘛~",
        }
        sp = fallback_lines.get(gk, f"{nick}这么晚还不睡呀，专门来陪人家聊天的吗~")
        return ShotPlan(speech=sp, gesture_key=gk, h3_prompt=build_fl2va_reply_prompt(sp, gk))
