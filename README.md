# Avatar 2D + VietVoice-TTS Tự Động 100% trên GitHub Actions

Bộ mã nguồn đóng gói sẵn để tự động biến **kịch bản JSON → giọng đọc tiếng Việt clone bằng VietVoice-TTS (CPU ONNX) → video avatar 2D nhép miệng (9:16 hoặc 16:9)** hoàn toàn miễn phí trên **GitHub Actions** (không cần GPU).

## Cấu trúc thư mục
- `assets/avatar_2d.png`: Nhân vật 2D đã tách nền sạch của bạn.
- `assets/ref_voice.wav` *(bạn tự thêm)*: Đoạn ghi âm rõ, không tạp âm dài **6–15 giây** giọng thật của bạn để clone giọng.
- `assets/ref_text.txt` *(bạn tự thêm)*: Nội dung chính xác của đoạn `ref_voice.wav`.
- `config/avatar_config.json`: Tọa độ mắt, miệng, góc nghiêng (`+8.6°`) và màu da.
- `jobs/example_short.json`: File kịch bản mẫu. Cứ đẩy file `jobs/*.json` mới lên repo là GitHub Actions tự chạy.
- `scripts/generate_voice.py`: Gọi `VietVoice-TTS` chạy CPU.
- `scripts/render_video.py`: Dựng video 9:16 hoặc 16:9 bằng Pillow + NumPy + FFmpeg.
- `scripts/pipeline.py`: Chạy gộp toàn bộ 1 lệnh.
- `.github/workflows/render-avatar.yml`: Workflow tự động trên GitHub Actions.

## Cách dùng (3 bước)
1. **Đưa lên GitHub:** Giải nén thư mục này, đẩy lên một repo mới trong tài khoản GitHub của bạn (ví dụ `avatar-auto`).
2. **Thêm giọng thật (tuỳ chọn):** Upload `assets/ref_voice.wav` (6–15 giây giọng rõ) và `assets/ref_text.txt` (chữ đúng với câu nói trong file đó). Nếu chưa upload, workflow vẫn tự chạy bằng giọng mẫu có sẵn để bạn test ngay.
3. **Tạo video tự động:**
   - Vào tab **Actions** → chọn **Auto Render 2D Avatar Video (VietVoice-TTS)** → bấm **Run workflow**.
   - Hoặc đẩy thêm file `jobs/bai_moi.json` (copy từ `jobs/example_short.json` rồi sửa nội dung).
   - Chờ vài phút, tải file `.mp4` ngay tại mục **Artifacts** của lượt chạy.

## Nếu bạn đã có sẵn file âm thanh (`.wav`/`.mp3`)
Bỏ qua bước TTS và truyền thẳng đường dẫn file âm thanh vào ô `audio_file` khi bấm **Run workflow**, hoặc chạy trên máy:
```bash
python3 scripts/pipeline.py --job jobs/example_short.json --audio path/to/voice.wav --format 9:16
```

## Lưu ý khi chạy trên máy cá nhân
Thư viện `vietvoicetts` import `torch` ngay cả khi chỉ suy luận ONNX CPU, mà package gốc không khai báo
`torch` trong dependencies — nên cần cài trước (bản CPU cho nhẹ):
```bash
pip install torch --index-url https://download.pytorch.org/whl/cpu
pip install -e "/tmp/VietVoice-TTS[cpu]"
```
