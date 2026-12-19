#!/usr/bin/env python3
"""
Tạo file giọng đọc tiếng Việt bằng VietVoice-TTS (CPU ONNX).
- Nếu có sẵn `assets/ref_voice.wav` (6-15 giây giọng thật của bạn): tự động clone giọng.
- Nếu chưa có file mẫu: tự động dùng giọng mẫu có sẵn (male/female, southern/northern/central) để test ngay.

Lưu ý API thật của vietvoicetts (đối chiếu với bản nguyenvulebinh/VietVoice-TTS):
  synthesize(text, output_path, gender=, group=, area=, emotion=, reference_audio=, reference_text=, config=)
  -> trả về THỜI LƯỢNG âm thanh (giây).
  `speed` KHÔNG phải tham số của synthesize; nó nằm trong ModelConfig(speed=...) -> truyền qua `config`.
  `group` chỉ dùng cho giọng preset, giá trị hợp lệ: story | news | audiobook | interview | review.
"""
import argparse
import json
from pathlib import Path


def generate_voice(text: str, out_wav: Path, voice_cfg: dict, root: Path) -> Path:
    from vietvoicetts import synthesize, ModelConfig

    out_wav.parent.mkdir(parents=True, exist_ok=True)
    ref_audio_rel = voice_cfg.get("reference_audio", "assets/ref_voice.wav")
    ref_text_rel = voice_cfg.get("reference_text_file", "assets/ref_text.txt")
    ref_audio = root / ref_audio_rel
    ref_text_path = root / ref_text_rel

    kwargs = {}

    # Tốc độ đọc thuộc ModelConfig, không phải tham số của synthesize()
    speed = float(voice_cfg.get("speed", 1.0) or 1.0)
    if abs(speed - 1.0) > 1e-6:
        kwargs["config"] = ModelConfig(speed=speed)
        print(f"[VietVoice] Tốc độ đọc: {speed}")

    if ref_audio.exists() and ref_audio.stat().st_size > 1000:
        kwargs["reference_audio"] = str(ref_audio)
        ref_text = str(voice_cfg.get("reference_text", "") or "").strip()
        if not ref_text and ref_text_path.exists():
            ref_text = ref_text_path.read_text(encoding="utf-8").strip()
        if ref_text:
            kwargs["reference_text"] = ref_text
        print(f"[VietVoice] Clone giọng từ: {ref_audio}")
    else:
        kwargs["gender"] = voice_cfg.get("gender", "male")
        kwargs["area"] = voice_cfg.get("area", "southern")
        if voice_cfg.get("group"):
            kwargs["group"] = voice_cfg["group"]
        if voice_cfg.get("emotion"):
            kwargs["emotion"] = voice_cfg["emotion"]
        print(
            f"[VietVoice] Chưa thấy {ref_audio_rel} -> dùng giọng preset "
            f"({kwargs['gender']}, {kwargs['area']}, {kwargs.get('emotion', 'neutral')})."
        )

    duration = synthesize(text, str(out_wav), **kwargs)
    print(f"[VietVoice] Hoàn tất: {out_wav} ({duration:.2f}s)")
    return out_wav


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--job", required=True, help="Đường dẫn file job JSON")
    parser.add_argument("--out", required=True, help="Đường dẫn file WAV đầu ra")
    args = parser.parse_args()

    root = Path(__file__).resolve().parent.parent
    job = json.loads(Path(args.job).read_text(encoding="utf-8"))
    generate_voice(job["script"], Path(args.out), job.get("voice", {}), root)


if __name__ == "__main__":
    main()
