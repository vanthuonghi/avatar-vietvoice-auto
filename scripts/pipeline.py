#!/usr/bin/env python3
"""
Pipeline tự động 100%:
  Job JSON -> VietVoice-TTS (clone giọng hoặc preset) -> Render MP4 avatar 2D nhép miệng.
Có thể truyền --audio để bỏ qua bước TTS nếu đã có sẵn file âm thanh.
"""
import argparse
import json
import subprocess
import sys
from pathlib import Path


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--job", required=True, help="Đường dẫn file job JSON")
    parser.add_argument("--audio", default=None, help="Tùy chọn: dùng file âm thanh có sẵn")
    parser.add_argument("--format", choices=["9:16", "16:9"], default=None)
    parser.add_argument("--high-res", action="store_true")
    args = parser.parse_args()

    root = Path(__file__).resolve().parent.parent
    job_path = Path(args.job).resolve()
    job = json.loads(job_path.read_text(encoding="utf-8"))
    job_id = job.get("id", job_path.stem)
    out_dir = root / "output"
    out_dir.mkdir(parents=True, exist_ok=True)

    if args.audio:
        audio_path = Path(args.audio).resolve()
        print(f"[Pipeline] Dùng file âm thanh có sẵn: {audio_path}")
    else:
        audio_path = out_dir / f"{job_id}.wav"
        subprocess.run(
            [sys.executable, str(root / "scripts/generate_voice.py"), "--job", str(job_path), "--out", str(audio_path)],
            check=True,
        )

    out_mp4 = out_dir / f"{job_id}.mp4"
    cmd = [
        sys.executable, str(root / "scripts/render_video.py"),
        "--job", str(job_path),
        "--audio", str(audio_path),
        "--out", str(out_mp4),
    ]
    if args.format:
        cmd += ["--format", args.format]
    if args.high_res:
        cmd += ["--high-res"]
    subprocess.run(cmd, check=True)
    print(f"[Pipeline] HOÀN TẤT VIDEO: {out_mp4}")


if __name__ == "__main__":
    main()
