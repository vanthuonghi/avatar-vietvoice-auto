#!/usr/bin/env python3
"""Render a private reference voice without publishing plaintext media."""
from __future__ import annotations
import argparse
import base64
import json
import os
from pathlib import Path
import re
import subprocess
import sys
import tempfile

from cryptography.hazmat.primitives.ciphers.aead import AESGCM

MAGIC = b"VANHI-AESGCM-V1\x00"
KEY_ENV = "VAN_HI_VOICE_KEY"
ROOT = Path(__file__).resolve().parent.parent


def load_key(key_file=None):
    value = Path(key_file).read_text(encoding="ascii").strip() if key_file else os.environ.get(KEY_ENV, "").strip()
    if not re.fullmatch(r"[0-9a-fA-F]{64}", value):
        raise ValueError("VAN_HI_VOICE_KEY is missing or invalid (64 hexadecimal characters required).")
    return bytes.fromhex(value)


def encrypt(data, key):
    nonce = os.urandom(12)
    return MAGIC + nonce + AESGCM(key).encrypt(nonce, data, MAGIC)


def decrypt(blob, key):
    if not blob.startswith(MAGIC) or len(blob) < len(MAGIC) + 12 + 16:
        raise ValueError("Unsupported or damaged encrypted file.")
    offset = len(MAGIC)
    return AESGCM(key).decrypt(blob[offset:offset + 12], blob[offset + 12:], MAGIC)


def transcribe_reference(sample_wav):
    # Multilingual Whisper runs on CPU; no audio is sent to an ASR API.
    from faster_whisper import WhisperModel
    print("Transcribing the reference in Vietnamese (Whisper small, CPU).", flush=True)
    model = WhisperModel("small", device="cpu", compute_type="int8", cpu_threads=2, num_workers=1)
    segments, info = model.transcribe(
        str(sample_wav), language="vi", beam_size=5, temperature=0.0,
        condition_on_previous_text=False, vad_filter=False,
    )
    text = " ".join(s.text.strip() for s in segments if s.text.strip()).strip()
    if len(text) < 8:
        raise RuntimeError("No usable Vietnamese reference transcript was recognized.")
    return text


def render(job_file):
    key = load_key()
    job_path = (ROOT / job_file).resolve()
    if not job_path.is_relative_to((ROOT / "private_jobs").resolve()) or job_path.suffix != ".json":
        raise ValueError("Select a JSON file under private_jobs/.")
    job = json.loads(job_path.read_text(encoding="utf-8"))
    job_id = str(job.get("id", ""))
    if not re.fullmatch(r"[a-zA-Z0-9_-]{1,80}", job_id):
        raise ValueError("Invalid job ID.")
    voice = job.setdefault("voice", {})
    # No key is inherited by the synthesis process.
    child_env = {k: v for k, v in os.environ.items() if k != KEY_ENV}
    source_b64 = ROOT / "assets/private/ref_voice_van_hi.m4a.aesgcm.b64"
    source = decrypt(base64.b64decode(source_b64.read_bytes()), key)
    plain_wav_out = ROOT / "output" / f"{job_id}.wav"
    plain_mp4_out = ROOT / "output" / f"{job_id}.mp4"
    encrypted_out = ROOT / "private_output" / f"{job_id}.mp4.aesgcm"
    if plain_wav_out.exists() or plain_mp4_out.exists():
        raise FileExistsError("Existing output would be overwritten.")
    encrypted_out.parent.mkdir(parents=True, exist_ok=True)
    try:
        with tempfile.TemporaryDirectory(prefix="vanhi-voice-", dir=os.environ.get("RUNNER_TEMP")) as td:
            temp = Path(td)
            sample_m4a = temp / "ref.m4a"
            sample_wav = temp / "ref.wav"
            sample_m4a.write_bytes(source)
            subprocess.run(["ffmpeg", "-hide_banner", "-loglevel", "error", "-y",
                "-ss", "0.65", "-i", str(sample_m4a), "-t", "7.75", "-ar", "24000",
                "-ac", "1", "-c:a", "pcm_s16le", str(sample_wav)],
                check=True, env=child_env, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
            if not sample_wav.is_file() or sample_wav.stat().st_size < 1000:
                raise RuntimeError("Reference WAV preparation failed.")
            voice["reference_audio"] = str(sample_wav)
            transcript = str(voice.get("reference_text", "")).strip() or transcribe_reference(sample_wav)
            voice["reference_text"] = transcript
            # Transcript is used only by the temporary job; never export it.
            # Existing generator will select clone mode because the reference exists.
            temp_job = temp / "job.json"
            temp_job.write_text(json.dumps(job, ensure_ascii=False), encoding="utf-8")
            print("Authenticated reference ready. Starting VietVoice clone and rendering.", flush=True)
            # Do not disclose reference content, model logs, or audio in public Actions logs.
            proc = subprocess.run([sys.executable, str(ROOT / "scripts/pipeline.py"), "--job", str(temp_job)],
                cwd=ROOT, env=child_env, stdout=subprocess.PIPE, stderr=subprocess.STDOUT)
            if proc.returncode != 0:
                # Only emit fixed allowlisted categories, not subprocess logs or speech content.
                allowed = ("ModuleNotFoundError", "ImportError", "FileNotFoundError", "HTTPError",
                           "ConnectionError", "TimeoutError", "InvalidArgument", "TypeError",
                           "ValueError", "RuntimeError", "AssertionError", "CalledProcessError")
                classes = [name for name in allowed if (name + ":").encode("ascii") in proc.stdout]
                stage = "video" if "[VietVoice] Hoàn tất:".encode("utf-8") in proc.stdout else "tts"
                print("Failure stage: " + stage, flush=True)
                print("Failure categories: " + (", ".join(classes) if classes else "unclassified"), flush=True)
                raise RuntimeError(f"Private render failed (exit {proc.returncode}); no plaintext was uploaded.")
            if not plain_mp4_out.is_file() or plain_mp4_out.stat().st_size < 1000:
                raise RuntimeError("Pipeline produced no valid output file.")
            # Probe the MP4 without disclosing stream text; reject missing audio or video.
            probe = subprocess.run(["ffprobe", "-v", "error", "-show_entries", "stream=codec_type",
                "-of", "json", str(plain_mp4_out)], capture_output=True, check=True, env=child_env)
            kinds = {x["codec_type"] for x in json.loads(probe.stdout)["streams"]}
            if not {"audio", "video"}.issubset(kinds):
                raise RuntimeError("Rendered MP4 lacks audio or video.")
            encrypted_out.write_bytes(encrypt(plain_mp4_out.read_bytes(), key))
            print("Render validated and encrypted. Only encrypted output will be uploaded.", flush=True)
    finally:
        plain_wav_out.unlink(missing_ok=True)
        plain_mp4_out.unlink(missing_ok=True)
    return encrypted_out


def main():
    p = argparse.ArgumentParser()
    subs = p.add_subparsers(dest="command", required=True)
    run = subs.add_parser("render")
    run.add_argument("--job", required=True)
    dec = subs.add_parser("decrypt-output")
    dec.add_argument("--input", required=True)
    dec.add_argument("--output", required=True)
    dec.add_argument("--key-file", required=True)
    args = p.parse_args()
    try:
        if args.command == "render":
            render(args.job)
        else:
            key = load_key(args.key_file)
            dst = Path(args.output)
            if dst.exists():
                raise FileExistsError("Output exists; choose a new path.")
            dst.write_bytes(decrypt(Path(args.input).read_bytes(), key))
            print("Output decrypted and authenticated.")
    except Exception as exc:
        # Do not print dependency internals or sensitive data.
        print(f"Private voice operation failed: {type(exc).__name__}.", file=sys.stderr)
        if isinstance(exc, (ValueError, RuntimeError, FileExistsError)):
            print(str(exc), file=sys.stderr)
        raise SystemExit(1)

if __name__ == "__main__":
    main()
