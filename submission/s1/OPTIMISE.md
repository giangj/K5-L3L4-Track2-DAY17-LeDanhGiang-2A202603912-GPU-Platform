# Nhật ký chẩn đoán và tối ưu GPU · S1

> Học viên: **Lê Danh Giang (`2A202603912`)** · GPU: **Tesla T4 (`15360 MiB`, `sm_75`)** · File code: [lab/s1/pipeline.py](../../lab/s1/pipeline.py) · Kết quả tổng hợp: [results/s1.json](../../results/s1.json).

## 1. Chẩn đoán nút thắt trước khi sửa (`profile --tag baseline`)

Từ [profile_baseline_summary.json](../../results/s1/profile_baseline_summary.json) và bảng `torch.profiler` khi chạy baseline:
- **Thời gian trung vị mỗi step train (`BATCH_SIZE = 16`):**
  - `waiting for data`: **`7.60 ms`** (~`26.7%` tổng thời gian step) — CPU phải dùng PIL phóng ảnh `32×32 → 64×64` và normalize `float32` tuần tự trên `NUM_WORKERS = 0`.
  - `move + compute`: **`20.91 ms`** (~`73.3%` tổng thời gian step).
- **Nghẽn CPU & đồng bộ:** `Self CPU time total = 1.334s` lớn gấp **2.66×** `Self CUDA time total = 500.839ms` (batch `16` quá nhỏ tạo 625 lần phóng kernel/epoch, lại gọi `loss.item()` ở mỗi step ép CPU chờ GPU sync; các kernel `aten::cudnn_convolution` và `convolution_backward` chạy hoàn toàn ở FP32 thay vì FP16 Tensor Cores trên T4).

## 2. Bảng tổng hợp các lượt đo

| Tag | Thay đổi chính | Train `img/s` (speed-up) | Train `loss_tail_mean` | Infer `img/s` (speed-up) | Infer `p95` (ms) | `T_cold` (s) | Agreement | File bằng chứng |
|---|---|---:|---:|---:|---:|---:|---:|---|
| `baseline` | Starter FP32, batch 16, PIL trên CPU | 794.80 (`1.00×`) | 1.8895 | 1,918.36 (`1.00×`) | 3.86 | 0.186 | 1.0000 | [bench_baseline.json](../../results/s1/bench_baseline.json) |
| `workers8_nohelp` | Chỉ đổi `NUM_WORKERS = 8` trên 2 vCPU | 799.57 (`1.01×`) | 1.9336 | 1,562.76 (`0.81×`) | 8.74 | 0.405 | 1.0000 | [bench_workers8_nohelp.json](../../results/s1/bench_workers8_nohelp.json) |
| `batch_loader` | Batch train `64` (`lr=0.08`), infer `256`, `NUM_WORKERS=2`, `pin_memory=True`, bỏ sync `.item()` từng step | 1,641.63 (`2.07×`) | 1.8281 | 2,797.88 (`1.46×`) | 24.03 | 0.491 | 1.0000 | [bench_batch_loader.json](../../results/s1/bench_batch_loader.json) |
| `gpu_preproc` | Truyền `uint8` 32×32 qua PCIe, `F.interpolate` 64×64 + normalize ngay trên GPU | 2,519.84 (`3.17×`) | 2.1061 | 7,137.80 (`3.72×`) | 27.09 | 0.271 | 0.9990 | [bench_gpu_preproc.json](../../results/s1/bench_gpu_preproc.json) |
| `amp_nhwc` | Bật `torch.amp.autocast('cuda', float16)` + `GradScaler`, `model.half()` khi infer, `channels_last`, `cudnn.benchmark=True` (`BATCH_SIZE=64, lr=0.08`) | **2,531.24 (`3.18×`)** | **1.8827** | **11,804.23 (`6.15×`)** | **14.83** | **0.425** | **0.9965** | [bench_amp_nhwc.json](../../results/s1/bench_amp_nhwc.json) |

*(Ghi chú kiểm tra hội tụ: `baseline` có `loss_tail_mean = 1.8895`, ngưỡng cho phép `1.15 × 1.8895 = 2.1729`. Lượt thử đầu dùng `BATCH_SIZE = 128, lr = 0.12` chỉ có 79 bước cập nhật/epoch nên loss cuối ở `2.285–2.349` vượt ngưỡng; giảm `BATCH_SIZE = 64, lr = 0.08` tạo 157 bước/epoch giúp `batch_loader` đạt `1.8281` và `amp_nhwc` đạt `1.8827`, đều tốt hơn baseline.)*

## 3. Phân tích từng lượt thay đổi

### Lượt 1 (`workers8_nohelp`) — Thay đổi KHÔNG giúp ích
- **Nút thắt định sửa:** Thử giảm `waiting for data = 7.60 ms` bằng cách tăng `NUM_WORKERS` từ `0` lên `8`.
- **Kết quả trước/sau:** Train gần như đứng yên (`794.80 → 799.57 img/s`, `1.01×`), còn **inference chậm đi 19%** (`1,918.36 → 1,562.76 img/s`, `0.81×`; `p95` tăng từ `3.86 ms` lên `8.74 ms`; `T_cold` tăng từ `0.186s` lên `0.405s`).
- **Vì sao không giúp ích:** Máy Colab miễn phí chỉ có **2 vCPU** ([results/env.json](../../results/env.json)). Tạo 8 worker process gây tranh chấp CPU, tốn chi phí fork/IPC để chuyển batch `float32` 64×64 qua bộ nhớ dùng chung trong khi GPU với batch 16 xử lý quá nhanh nên toàn bộ thời gian thêm bị lộ ra ở bước khởi tạo worker và chuyển ngữ cảnh.

### Lượt 2 (`batch_loader`)
- **Nút thắt thấy trước khi sửa:** Batch 16 không đủ bão hòa GPU, gọi `loss.item()` ở mỗi step ép CPU–GPU sync 625 lần/epoch, và chưa bật `pin_memory` + `non_blocking`.
- **Thay đổi:** Tăng `BATCH_SIZE = 64` (`lr = 0.08`), `INFER_BATCH = 256`, `NUM_WORKERS = 2` (khớp 2 vCPU), `pin_memory=True`, `set_to_none=True`, và chỉ gọi `.cpu().tolist()` một lần sau khi kết thúc epoch.
- **Kết quả:** Train tăng lên **`1,641.63 img/s` (`2.07×`)**, `loss_tail_mean = 1.8281`; infer tăng lên **`2,797.88 img/s` (`1.46×`)**. Infer tăng ít hơn train vì nút thắt lớn nhất lúc này chuyển sang **PIL resize trên 2 vCPU** cho 10,000 ảnh test.

### Lượt 3 (`gpu_preproc`)
- **Nút thắt thấy trước khi sửa:** Ở lượt 2, CPU vẫn phải giải nén/resize từng ảnh bằng `PIL.Image` và đẩy tensor `float32` 64×64 qua PCIe (gấp 16× dung lượng `uint8` 32×32).
- **Thay đổi:** Lưu tensor `uint8` 32×32 (`N, 3, 32, 32`) sẵn trong `ParcelImages`, truyền `uint8` thẳng lên GPU, rồi thực hiện `F.interpolate(..., size=(64, 64), mode="bilinear")` và chuẩn hóa `(x/255 - mean)/std` trên GPU.
- **Kết quả:** Infer nhảy vọt từ `2,797.88` lên **`7,137.80 img/s` (`3.72×` baseline)**, train đạt **`2,519.84 img/s` (`3.17×`)** (`agreement = 0.9990`). Lúc này nút thắt chuyển hẳn về tốc độ tính toán FP32 trên CUDA cores.

### Lượt 4 (`amp_nhwc`) — Cấu hình tốt nhất được export (`results/s1.json`)
- **Nút thắt thấy trước khi sửa:** Tesla T4 có FP16 Tensor Cores (`sm_75`) nhưng convolution vẫn chạy FP32 định dạng NCHW mặc định.
- **Thay đổi:** Chuyển model và tensor sang `torch.channels_last` (NHWC), bật `torch.backends.cudnn.benchmark = True`, dùng `torch.amp.autocast("cuda", float16)` + `GradScaler` khi train và `model.half()` khi infer.
- **Kết quả:** Infer đạt **`11,804.23 img/s` (`6.15×` baseline)**, `p50 = 6.64 ms`, `p95 = 14.83 ms`, `T_cold_s = 0.425 s`, `agreement = 0.9965 >= 0.98`; train đạt **`2,531.24 img/s` (`3.18×`)** với `loss_tail_mean = 1.8827`.
- **Liên hệ sang S2 & S3:** Throughput `11,804.23 img/s` và `T_cold_s = 0.425 s` được export vào [results/s1.json](../../results/s1.json) làm đầu vào cho autoscaler ở S2 và bài toán sizing ở S3.
