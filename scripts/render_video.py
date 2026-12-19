#!/usr/bin/env python3
"""
Dựng video giáo dục 2D nhép miệng tự động bằng CPU (Python + Pillow + NumPy + FFmpeg).
Hỗ trợ cả:
  - 9:16 (Short / Reels / TikTok): 720x1280 (mặc định, nhanh) hoặc 1080x1920 (--high-res)
  - 16:9 (YouTube explainer): 1280x720 (mặc định) hoặc 1920x1080 (--high-res)
"""
import argparse
import json
import math
import re
import subprocess
import wave
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFilter, ImageFont

FPS = 30

# Bảng màu hiện đại cho nội dung giáo dục & AI
NAVY_DARK = (14, 24, 44)
NAVY_MID = (26, 44, 78)
CREAM_TOP = (247, 245, 240)
CREAM_BOT = (233, 229, 219)
AMBER = (245, 166, 35)
AMBER_DEEP = (217, 130, 24)
AMBER_LIGHT = (254, 243, 221)
CYAN = (56, 189, 248)
GREEN = (4, 120, 87)
GREEN_BG = (209, 250, 229)
WHITE = (255, 255, 255)
TEXT_DARK = (20, 30, 48)
TEXT_MUTED = (95, 110, 130)
CARD_BORDER = (224, 220, 210)


def find_font(weight="Regular", size=24):
    candidates = [
        f"/usr/share/fonts/opentype/inter/Inter-{weight}.otf",
        f"/usr/share/fonts/truetype/inter/Inter-{weight}.ttf",
        f"/usr/share/fonts/truetype/dejavu/DejaVuSans-{'Bold' if weight in ('Bold', 'ExtraBold', 'SemiBold') else ''}.ttf".replace("-.ttf", ".ttf"),
        "/usr/share/fonts/truetype/noto/NotoSans-Bold.ttf" if weight in ("Bold", "ExtraBold", "SemiBold") else "/usr/share/fonts/truetype/noto/NotoSans-Regular.ttf",
    ]
    for path in candidates:
        p = Path(path)
        if p.exists():
            return ImageFont.truetype(str(p), size)
    return ImageFont.load_default()


def convert_to_pcm_wav(src_audio: Path, dst_wav: Path) -> Path:
    """Chuẩn hóa mọi định dạng audio đầu vào (mp3/m4a/wav) về WAV 24kHz mono PCM."""
    dst_wav.parent.mkdir(parents=True, exist_ok=True)
    cmd = [
        "ffmpeg", "-y", "-i", str(src_audio),
        "-ac", "1", "-ar", "24000", "-sample_fmt", "s16",
        str(dst_wav),
    ]
    subprocess.run(cmd, check=True, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    return dst_wav


def analyze_audio(wav_path: Path, fps: int):
    with wave.open(str(wav_path), "rb") as wf:
        sr = wf.getframerate()
        n = wf.getnframes()
        raw = wf.readframes(n)
        audio = np.frombuffer(raw, dtype=np.int16).astype(np.float32) / 32768.0
    dur = len(audio) / sr
    n_frames = max(1, int(math.ceil(dur * fps)))
    hop = sr / fps
    rms = np.zeros(n_frames, dtype=np.float32)
    zcr = np.zeros(n_frames, dtype=np.float32)
    for i in range(n_frames):
        s = int(i * hop)
        e = min(len(audio), int((i + 1) * hop))
        seg = audio[s:e]
        if len(seg) > 1:
            rms[i] = float(np.sqrt(np.mean(seg ** 2)))
            zcr[i] = float(np.mean(np.abs(np.diff(np.signbit(seg)))))
    peak = float(np.percentile(rms, 97)) if len(rms) else 1.0
    env = np.clip(rms / (peak + 1e-9), 0.0, 1.0)
    smooth = np.zeros_like(env)
    for i in range(n_frames):
        w0 = env[i]
        w1 = env[i - 1] if i >= 1 else 0.0
        w2 = env[i - 2] if i >= 2 else 0.0
        smooth[i] = 0.55 * w0 + 0.30 * w1 + 0.15 * w2
    return dur, n_frames, smooth, zcr


def build_auto_subtitles(script: str, duration: float, max_chars: int = 58):
    """Tự động chia kịch bản thành các cụm phụ đề ngắn tỉ lệ theo số ký tự."""
    raw_sentences = [s.strip() for s in re.split(r"(?<=[.!?;:])\s+", script.strip()) if s.strip()]
    chunks = []
    for sent in raw_sentences:
        words = sent.split()
        cur = ""
        for w in words:
            nxt = (cur + " " + w).strip()
            if len(nxt) <= max_chars:
                cur = nxt
            else:
                if cur:
                    chunks.append(cur)
                cur = w
        if cur:
            chunks.append(cur)
    if not chunks:
        return []
    weights = [max(4, len(c)) for c in chunks]
    total_w = sum(weights)
    subs = []
    cur_t = 0.0
    for c, w in zip(chunks, weights):
        seg_d = duration * (w / total_w)
        subs.append((cur_t, cur_t + seg_d, c))
        cur_t += seg_d
    return subs


def wrap_lines(draw, text, font, max_w):
    words = text.split()
    lines, cur = [], ""
    for w in words:
        test = (cur + " " + w).strip()
        bb = draw.textbbox((0, 0), test, font=font)
        if bb[2] - bb[0] <= max_w:
            cur = test
        else:
            if cur:
                lines.append(cur)
            cur = w
    if cur:
        lines.append(cur)
    return lines


def draw_centered_multiline(draw, cx, y, lines, font, fill, line_gap=8):
    cur_y = y
    for line in lines:
        bb = draw.textbbox((0, 0), line, font=font)
        tw = bb[2] - bb[0]
        th = bb[3] - bb[1]
        draw.text((cx - tw // 2, cur_y), line, font=font, fill=fill)
        cur_y += th + line_gap


def ease_out(x):
    x = max(0.0, min(1.0, x))
    return 1.0 - (1.0 - x) ** 3


def make_tilted_mouth_patch(cfg, open_amt, mouth_width_scale):
    pw, ph = 140, 90
    patch = Image.new("RGBA", (pw, ph), (0, 0, 0, 0))
    d = ImageDraw.Draw(patch, "RGBA")
    cx, cy = pw // 2, ph // 2 - 2
    skin = tuple(cfg["skin_rgb"])
    skin_shadow = tuple(cfg["skin_shadow_rgb"])
    lip_soft = tuple(cfg["lip_soft_rgb"])
    m_dark = tuple(cfg["mouth_dark_rgb"])
    m_out = tuple(cfg["mouth_outline_rgb"])
    tongue = tuple(cfg["tongue_rgb"])
    teeth = tuple(cfg["teeth_rgb"])

    d.ellipse((cx - 56, cy - 16, cx + 56, cy + 22), fill=(*skin, 255))
    mw = int((34 + 10 * open_amt) * mouth_width_scale)
    mh = int(6 + 26 * open_amt)
    top_y = cy - int(mh * 0.30)
    bot_y = top_y + mh
    d.rounded_rectangle((cx - mw - 3, top_y - 3, cx + mw + 3, bot_y + 4), radius=max(5, int(mh * 0.56)), fill=(*lip_soft, 255))
    d.rounded_rectangle((cx - mw, top_y, cx + mw, bot_y), radius=max(4, int(mh * 0.52)), fill=(*m_dark, 255), outline=(*m_out, 255), width=2)
    if open_amt > 0.24:
        th = max(4, int(mh * 0.25))
        d.rounded_rectangle((cx - mw + 8, top_y + 2, cx + mw - 8, top_y + 2 + th), radius=3, fill=(*teeth, 255))
    if open_amt > 0.42:
        tw = int(mw * 0.58)
        th = max(5, int(mh * 0.38))
        d.ellipse((cx - tw, bot_y - th - 1, cx + tw, bot_y - 1), fill=(*tongue, 255))
    d.arc((cx - mw - 8, cy - 8, cx + mw + 8, cy + 12), start=15, end=165, fill=(*skin_shadow, 120), width=2)
    return patch.rotate(-float(cfg["tilt_deg"]), resample=Image.Resampling.BICUBIC, expand=False)


def make_tilted_blink_patch(cfg, blink_amt):
    eye_w = int(cfg.get("eye_width", 64))
    eye_h = int(cfg.get("eye_height", 30))
    skin = tuple(cfg["skin_rgb"])
    eye_line = tuple(cfg["eye_line_rgb"])
    pw, ph = eye_w + 20, eye_h + 20
    patch = Image.new("RGBA", (pw, ph), (0, 0, 0, 0))
    d = ImageDraw.Draw(patch, "RGBA")
    cx, cy = pw // 2, ph // 2
    rx, ry = eye_w // 2, eye_h // 2
    if blink_amt >= 0.80:
        d.ellipse((cx - rx, cy - ry, cx + rx, cy + ry), fill=(*skin, 255))
        d.arc((cx - rx + 6, cy - 5, cx + rx - 6, cy + 11), start=10, end=170, fill=(*eye_line, 255), width=4)
    else:
        lid_h = int((2 * ry) * blink_amt)
        d.rectangle((cx - rx, cy - ry, cx + rx, cy - ry + lid_h), fill=(*skin, 255))
        d.line((cx - rx + 6, cy - ry + lid_h, cx + rx - 6, cy - ry + lid_h), fill=(*eye_line, 255), width=3)
    return patch.rotate(-float(cfg["tilt_deg"]), resample=Image.Resampling.BICUBIC, expand=False)


def render_avatar_face(base_rgba, cfg, open_amt, mw_scale, blink):
    im = base_rgba.copy()
    if open_amt > 0.08:
        mp = make_tilted_mouth_patch(cfg, open_amt, mw_scale)
        mc = cfg["mouth_center"]
        im.alpha_composite(mp, (mc[0] - mp.width // 2, mc[1] - mp.height // 2))
    if blink > 0.08:
        ep = make_tilted_blink_patch(cfg, blink)
        for key in ("left_eye", "right_eye"):
            ec = cfg[key]
            im.alpha_composite(ep, (ec[0] - ep.width // 2, ec[1] - ep.height // 2))
    return im


def make_gradient_bg(w, h, top_rgb, bot_rgb, dark=True):
    arr = np.zeros((h, w, 3), dtype=np.uint8)
    for y in range(h):
        t = y / max(1, h - 1)
        arr[y, :, 0] = int(top_rgb[0] * (1 - t) + bot_rgb[0] * t)
        arr[y, :, 1] = int(top_rgb[1] * (1 - t) + bot_rgb[1] * t)
        arr[y, :, 2] = int(top_rgb[2] * (1 - t) + bot_rgb[2] * t)
    bg = Image.fromarray(arr, mode="RGB").convert("RGBA")
    ov = Image.new("RGBA", (w, h), (0, 0, 0, 0))
    d = ImageDraw.Draw(ov, "RGBA")
    if dark:
        d.ellipse((-140, -120, int(w * 0.45), int(w * 0.45)), fill=(56, 189, 248, 22))
        d.ellipse((int(w * 0.58), int(h * 0.42), w + 180, int(h * 0.42) + 460), fill=(245, 166, 35, 20))
    else:
        d.ellipse((-120, -120, 260, 260), fill=(24, 43, 73, 14))
        d.ellipse((w - 240, h - 240, w + 140, h + 140), fill=(217, 130, 24, 18))
    return Image.alpha_composite(bg, ov)


def render_video(job: dict, cfg: dict, audio_wav: Path, out_mp4: Path, root: Path, fmt: str, high_res: bool):
    is_vertical = (fmt == "9:16")
    if is_vertical:
        W, H = (720, 1280)
    else:
        W, H = (1280, 720)

    av_path = root / cfg["image_path"]
    clean_av = Image.open(av_path).convert("RGBA")
    dur, n_frames, env, zcr = analyze_audio(audio_wav, FPS)
    subs = build_auto_subtitles(job.get("script", ""), dur, max_chars=52 if is_vertical else 76)
    steps = job.get("steps", [])

    # Tính thời điểm xuất hiện tự động cho từng thẻ nội dung
    n_steps = max(1, len(steps))
    intro_dur = min(3.2, dur * 0.16)
    outro_start = max(intro_dur + 1.0, dur - 2.6)
    step_span = (outro_start - intro_dur) / n_steps

    f_badge = find_font("Bold", 17 if is_vertical else 16)
    f_title = find_font("ExtraBold", 46 if is_vertical else 40)
    f_card_tag = find_font("Bold", 16)
    f_card_title = find_font("Bold", 26 if is_vertical else 23)
    f_card_desc = find_font("Regular", 20 if is_vertical else 18)
    f_sub = find_font("Bold" if is_vertical else "SemiBold", 24 if is_vertical else 21)
    f_name = find_font("Bold", 21 if is_vertical else 19)
    f_role = find_font("Medium", 15 if is_vertical else 14)
    f_cta = find_font("ExtraBold", 28)

    bg_base = make_gradient_bg(W, H, NAVY_DARK if is_vertical else CREAM_TOP, NAVY_MID if is_vertical else CREAM_BOT, dark=is_vertical)

    if is_vertical:
        sx0, sy0, sx1, sy1 = 84, 588, 636, 1086
    else:
        sx0, sy0, sx1, sy1 = 800, 62, 1218, 594
    sw, sh = sx1 - sx0, sy1 - sy0
    stage_mask = Image.new("L", (sw, sh), 0)
    ImageDraw.Draw(stage_mask).rounded_rectangle((0, 0, sw, sh), radius=32 if is_vertical else 28, fill=255)

    shadow = Image.new("RGBA", (W, H), (0, 0, 0, 0))
    ImageDraw.Draw(shadow).rounded_rectangle((sx0, sy0 + 8, sx1, sy1 + 12), radius=32 if is_vertical else 28, fill=(0, 0, 0, 85 if is_vertical else 32))
    shadow = shadow.filter(ImageFilter.GaussianBlur(radius=16))
    bg_shadow = Image.alpha_composite(bg_base, shadow)

    out_mp4.parent.mkdir(parents=True, exist_ok=True)
    vf_args = ["-vf", f"scale={'1080:1920' if is_vertical else '1920:1080'}:flags=lanczos"] if high_res else []
    ffmpeg_cmd = [
        "ffmpeg", "-y",
        "-f", "rawvideo", "-vcodec", "rawvideo",
        "-s", f"{W}x{H}", "-pix_fmt", "rgb24", "-r", str(FPS),
        "-i", "-",
        "-i", str(audio_wav),
        *vf_args,
        "-c:v", "libx264", "-preset", "medium", "-crf", "20", "-pix_fmt", "yuv420p",
        "-c:a", "aac", "-b:a", "192k",
        "-shortest", "-movflags", "+faststart",
        str(out_mp4),
    ]
    proc = subprocess.Popen(ffmpeg_cmd, stdin=subprocess.PIPE)

    # Tự sinh lịch chớp mắt đều đặn ~3.4s/lần
    blink_times = [round(2.4 + k * 3.4, 2) for k in range(int(dur / 3.4) + 1)]

    badge_txt = job.get("badge", "KIẾN THỨC GIÁO DỤC")
    title_txt = job.get("title", "Video bài học 2D")
    speaker_name = job.get("speaker_name", cfg.get("name", "Avatar 2D"))
    speaker_role = job.get("speaker_role", cfg.get("subtitle", "Lip-Sync tự động"))
    cta_title = job.get("cta_title", "Bạn thấy hữu ích chứ?")
    cta_btn = job.get("cta_button", "THEO DÕI KÊNH NHÉ")

    for i in range(n_frames):
        t = i / FPS
        e = float(env[i])
        z = float(zcr[i])

        blink = 0.0
        for bt in blink_times:
            dt = abs(t - bt)
            if dt < 0.09:
                blink = max(blink, 1.0 - (dt / 0.09) ** 1.6)

        if e < 0.09:
            open_amt = 0.0
        elif e < 0.28:
            open_amt = 0.28 + (e - 0.09) * 1.4
        else:
            open_amt = min(1.0, 0.55 + (e - 0.28) * 0.72)
        mw_scale = 0.86 + 0.22 * min(1.0, z / 0.20)

        frame = bg_shadow.copy()
        ov = Image.new("RGBA", (W, H), (0, 0, 0, 0))
        d = ImageDraw.Draw(ov, "RGBA")

        # Thanh tiến độ trên cùng
        prog = min(1.0, t / max(0.01, dur))
        d.rectangle((0, 0, W, 7), fill=(255, 255, 255, 35) if is_vertical else (224, 220, 210, 255))
        d.rectangle((0, 0, int(W * prog), 7), fill=(*(AMBER if is_vertical else AMBER_DEEP), 255))

        if is_vertical:
            # --- LAYOUT DỌC 9:16 ---
            bb = d.textbbox((0, 0), badge_txt, font=f_badge)
            bw = bb[2] - bb[0] + 40
            d.rounded_rectangle((W // 2 - bw // 2, 46, W // 2 + bw // 2, 86), radius=20, fill=(245, 166, 35, 38), outline=(*AMBER, 190), width=2)
            d.text((W // 2 - (bb[2] - bb[0]) // 2, 55), badge_txt, font=f_badge, fill=(*AMBER, 255))

            draw_centered_multiline(d, W // 2, 112, title_txt.split("\n"), f_title, (*WHITE, 255), line_gap=10)

            lx, rx = 48, W - 48
            if t >= outro_start:
                p = ease_out((t - outro_start) / 0.35)
                y_off = int((1 - p) * 18)
                d.rounded_rectangle((lx, 294 + y_off, rx, 514 + y_off), radius=28, fill=(*AMBER, 255))
                draw_centered_multiline(d, W // 2, 342 + y_off, cta_title.split("\n"), f_cta, (*NAVY_DARK, 255), line_gap=10)
                d.rounded_rectangle((164, 444 + y_off, 556, 488 + y_off), radius=22, fill=(*NAVY_DARK, 255))
                draw_centered_multiline(d, W // 2, 454 + y_off, [cta_btn], f_badge, (*WHITE, 255), line_gap=0)
            elif steps:
                cur_idx = min(len(steps) - 1, max(0, int((t - intro_dur) / max(0.5, step_span)))) if t >= intro_dur else 0
                st_data = steps[cur_idx]
                p = ease_out(((t - intro_dur) - cur_idx * step_span) / 0.40) if t >= intro_dur else ease_out(t / 0.45)
                y_off = int((1 - p) * 18)
                d.rounded_rectangle((lx, 292 + y_off, rx, 520 + y_off), radius=26, fill=(255, 255, 255, 250), outline=(*AMBER, 255), width=4)
                tag_txt = st_data.get("tag", f"BƯỚC {cur_idx + 1:02d}")
                tb = d.textbbox((0, 0), tag_txt, font=f_card_tag)
                d.rounded_rectangle((lx + 28, 322 + y_off, lx + 28 + (tb[2] - tb[0]) + 32, 356 + y_off), radius=14, fill=(*GREEN_BG, 255))
                d.text((lx + 44, 328 + y_off), tag_txt, font=f_card_tag, fill=(*GREEN, 255))
                d.text((lx + 28, 374 + y_off), st_data.get("title", ""), font=f_card_title, fill=(*TEXT_DARK, 255))
                desc_lines = wrap_lines(d, st_data.get("desc", ""), f_card_desc, rx - lx - 56)
                cy_d = 418 + y_off
                for dl in desc_lines[:3]:
                    d.text((lx + 28, cy_d), dl, font=f_card_desc, fill=(*TEXT_MUTED, 255))
                    cy_d += 28
        else:
            # --- LAYOUT NGANG 16:9 ---
            lx = 62
            bb = d.textbbox((0, 0), badge_txt, font=f_badge)
            bw = bb[2] - bb[0] + 32
            d.rounded_rectangle((lx, 62, lx + bw, 98), radius=18, fill=(*AMBER_LIGHT, 255), outline=(*AMBER_DEEP, 90), width=1)
            d.text((lx + 16, 70), badge_txt, font=f_badge, fill=(*AMBER_DEEP, 255))

            ty = 118
            for line in title_txt.split("\n")[:2]:
                d.text((lx, ty), line, font=f_title, fill=(*NAVY_DARK, 255))
                ty += 50
            d.rounded_rectangle((lx, ty + 8, lx + 86, ty + 14), radius=3, fill=(*AMBER_DEEP, 255))

            cy = 258
            for idx, st_data in enumerate(steps[:3]):
                appear_t = intro_dur + idx * step_span
                next_t = intro_dur + (idx + 1) * step_span if idx + 1 < len(steps) else outro_start
                is_active = appear_t <= t < next_t
                if t < appear_t - 0.1:
                    d.rounded_rectangle((lx, cy, lx + 682, cy + 98), radius=18, fill=(255, 255, 255, 110), outline=(224, 220, 210, 140), width=1)
                    d.text((lx + 24, cy + 33), f"{idx + 1:02d}", font=f_card_title, fill=(185, 185, 185, 180))
                    d.text((lx + 84, cy + 35), "Sắp chia sẻ...", font=f_card_desc, fill=(175, 175, 175, 170))
                else:
                    p = ease_out((t - appear_t) / 0.45)
                    alpha = int(255 * p)
                    cx0 = lx + int((1 - p) * 26)
                    b_col = (*AMBER_DEEP, alpha) if is_active else (*CARD_BORDER, alpha)
                    d.rounded_rectangle((cx0, cy, cx0 + 682, cy + 98), radius=18, fill=(255, 255, 255, alpha), outline=b_col, width=3 if is_active else 1)
                    pill_fill = (*NAVY_DARK, alpha) if is_active else (238, 241, 246, alpha)
                    pill_txt = (*WHITE, alpha) if is_active else (*NAVY_DARK, alpha)
                    d.rounded_rectangle((cx0 + 20, cy + 23, cx0 + 72, cy + 75), radius=14, fill=pill_fill)
                    num_s = f"{idx + 1:02d}"
                    nb = d.textbbox((0, 0), num_s, font=f_card_title)
                    d.text((cx0 + 46 - (nb[2] - nb[0]) // 2, cy + 34), num_s, font=f_card_title, fill=pill_txt)
                    d.text((cx0 + 92, cy + 20), st_data.get("title", ""), font=f_card_title, fill=(*TEXT_DARK, alpha))
                    d.text((cx0 + 92, cy + 54), st_data.get("desc", ""), font=f_card_desc, fill=(*TEXT_MUTED, alpha))
                cy += 116

        frame = Image.alpha_composite(frame, ov)

        # --- KHUNG AVATAR 2D ---
        stage = Image.new("RGBA", (sw, sh), (248, 250, 252, 255) if is_vertical else (*WHITE, 255))
        sd = ImageDraw.Draw(stage, "RGBA")
        sd.ellipse((28, 24, sw - 28, sh - 84), fill=(232, 240, 250, 255))

        av_frame = render_avatar_face(clean_av, cfg, open_amt, mw_scale, blink)
        breathe_y = math.sin(t * 2.1) * 3.0 - e * 3.8
        sway_deg = math.sin(t * 1.15) * 0.7
        av_scale = 0.56 if is_vertical else 0.50
        nw, nh = int(1024 * av_scale), int(1024 * av_scale)
        av_res = av_frame.resize((nw, nh), Image.Resampling.LANCZOS).rotate(sway_deg, resample=Image.Resampling.BICUBIC, expand=False)
        ax = (sw - nw) // 2 - 4
        ay = int(sh - 86 - nh + (88 if is_vertical else 52) + breathe_y)
        stage.alpha_composite(av_res, (ax, ay))

        sd.rectangle((0, sh - 86, sw, sh), fill=(*NAVY_DARK, 255))
        sd.text((24, sh - 68), speaker_name, font=f_name, fill=(*WHITE, 255))
        sd.text((24, sh - 38), speaker_role, font=f_role, fill=(148, 163, 184, 255))

        n_bars = 10 if is_vertical else 9
        bx0 = sw - (146 if is_vertical else 124)
        byc = sh - 43
        for b in range(n_bars):
            phase = math.sin(t * 14.5 + b * 0.85) * 0.5 + 0.5
            bh = int(6 + (5 + 28 * phase) * max(0.08, e))
            bx = bx0 + b * (12 if is_vertical else 11)
            sd.rounded_rectangle((bx, byc - bh // 2, bx + 6, byc + bh // 2), radius=3, fill=(*AMBER, 255))

        stage_r = Image.new("RGBA", (sw, sh), (0, 0, 0, 0))
        stage_r.paste(stage, (0, 0), stage_mask)
        frame.alpha_composite(stage_r, (sx0, sy0))

        ov2 = Image.new("RGBA", (W, H), (0, 0, 0, 0))
        d2 = ImageDraw.Draw(ov2, "RGBA")
        d2.rounded_rectangle((sx0, sy0, sx1, sy1), radius=32 if is_vertical else 28, outline=(255, 255, 255, 220) if is_vertical else (*CARD_BORDER, 255), width=3 if is_vertical else 2)

        # --- PHỤ ĐỀ TỰ ĐỘNG ---
        cur_sub = ""
        for (st, en, txt) in subs:
            if st <= t <= en:
                cur_sub = txt
                break
        if cur_sub:
            if is_vertical:
                lines = wrap_lines(d2, cur_sub, f_sub, W - 120)[:2]
                d2.rounded_rectangle((42, 1118, W - 42, 1236), radius=22, fill=(10, 18, 34, 235), outline=(56, 189, 248, 90), width=2)
                draw_centered_multiline(d2, W // 2, 1146 if len(lines) == 2 else 1164, lines, f_sub, (*WHITE, 255), line_gap=8)
            else:
                d2.rounded_rectangle((62, 620, 1218, 686), radius=16, fill=(24, 43, 73, 240))
                sb = d2.textbbox((0, 0), cur_sub, font=f_sub)
                d2.text((640 - (sb[2] - sb[0]) // 2, 640), cur_sub, font=f_sub, fill=(*WHITE, 255))

        frame = Image.alpha_composite(frame, ov2)
        proc.stdin.write(frame.convert("RGB").tobytes())

    proc.stdin.close()
    rc = proc.wait()
    if rc != 0:
        raise RuntimeError(f"ffmpeg exited with {rc}")
    size_mb = out_mp4.stat().st_size / (1024 * 1024)
    print(f"[Render] DONE -> {out_mp4} ({size_mb:.2f} MB)")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--job", required=True)
    parser.add_argument("--audio", required=True)
    parser.add_argument("--out", required=True)
    parser.add_argument("--format", choices=["9:16", "16:9"], default=None)
    parser.add_argument("--high-res", action="store_true")
    parser.add_argument("--config", default=None)
    args = parser.parse_args()

    root = Path(__file__).resolve().parent.parent
    job = json.loads(Path(args.job).read_text(encoding="utf-8"))
    cfg_path = Path(args.config) if args.config else root / "config/avatar_config.json"
    cfg = json.loads(cfg_path.read_text(encoding="utf-8"))
    fmt = args.format or job.get("format", "9:16")
    high_res = args.high_res or bool(job.get("high_res", False))

    pcm_wav = convert_to_pcm_wav(Path(args.audio), root / "output/_tmp_audio_24k.wav")
    render_video(job, cfg, pcm_wav, Path(args.out), root, fmt, high_res)
    if pcm_wav.exists():
        pcm_wav.unlink()


if __name__ == "__main__":
    main()
