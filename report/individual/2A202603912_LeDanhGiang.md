# Báo cáo cá nhân · Lab 17

## 1. Thông tin học viên

- Họ và tên: Lê Danh Giang
- MSSV: 2A202603912
- Lớp: K5 · L3/L4 · Track 2
- Email: giangj@users.noreply.github.com
- Link repo bài nộp: https://github.com/giangj/K5-L3L4-Track2-DAY17-LeDanhGiang-2A202603912-GPU-Platform
- Ngày học Day17 theo lịch lớp: 2026-12-01 (Day17)
- Môi trường S1 và laptop S2: S1 trên Google Colab (`Tesla T4 15360 MiB`, `Driver 580.82.07`, `CUDA 13.0`, `cuDNN 92800`, `PyTorch 2.14.1+cu130`, `Python 3.13.16`, `2 vCPU`) | Laptop S2/S3 trên Windows (`Intel Core i3-7020U` 2 nhân / 4 luồng, `Python 3.11.9`)
- Nguồn S1: Số đo thật trên GPU Tesla T4 của Google Colab (khai báo `2A202603912` trong [submission/student.txt](../../submission/student.txt)), không dùng fixture dự phòng.

## 2. Tóm tắt cách làm

Bài lab đi xuyên suốt 3 tầng của hạ tầng AI từ đơn GPU tới thiết kế cụm sản phẩm:
1. **S1 (GPU đơn):** Chẩn đoán bằng `torch.profiler` cho thấy baseline FP32 (`BATCH_SIZE=16`) bị nghẽn bởi chuẩn bị ảnh PIL trên CPU (`7.60 ms/step`) và tính toán FP32 với batch nhỏ (`20.91 ms/step`, `Self CPU` gấp 2.66× `Self CUDA`). Sau khi giữ lại 1 phép thử thất bại (`workers8_nohelp`) và tối ưu qua 3 bước kế tiếp (`batch_loader`, `gpu_preproc`, `amp_nhwc`), inference tăng **`6.15×`** (`1,918.36 → 11,804.23 img/s`, `T_cold_s = 0.425s`) và training tăng **`3.18×`** (`794.80 → 2,531.24 img/s`) với độ khớp dự đoán `0.9965` và `loss_tail_mean` tốt hơn baseline (`1.8827 < 1.8895`).
2. **S2 (Cụm trên laptop):** Ghi nhận và commit dự đoán trước khi đo `matrix`, sửa `spawn` guard và pickling trong `demo_spawn`/`executors`, sửa bất đồng bộ `asyncio.Semaphore`, phân tích đường scaling Amdahl (`s ≈ 0.518`), sửa lỗi lệch tải + hash ngẫu nhiên khi `shard`, và cài đặt `policy_queue` thắng `policy_cpu` **50.7×** về chi phí trên `T_cold_s = 0.425s` thật từ S1.
3. **S3 (Scale 100×):** Dùng số đo S1 (`X_gpu_img_s = 11,804.23 img/s`, `T_cold_s = 0.425s`) và S2 (`p95_wait = 2s` vs `121s`) để thiết kế hệ thống phân loại ảnh kiện hàng LogiX-VN phục vụ `10,000 req/s` (`p95 <= 200 ms`) gồm 2 tầng, 3 manifest Kubernetes/KEDA hợp lệ (`19/19 checks pass`).

Cả 5 checkpoint **CP1–CP5** đều đã hoàn thành và kiểm tra bằng script (`14/14` status, `67/67` scripted points, `0` lỗi `FROZEN.sha256`).

## 3. Kết quả và bằng chứng

### S1 — GPU

- Stack & môi trường: [results/env.json](../../results/env.json) và [STACK.md](../../submission/s1/STACK.md)
- Phân tích & nhật ký tối ưu: [OPTIMISE.md](../../submission/s1/OPTIMISE.md)
- Code đã tối ưu: [lab/s1/pipeline.py](../../lab/s1/pipeline.py)
- File export tổng hợp: [results/s1.json](../../results/s1.json) (export từ tag `amp_nhwc`)
- Raw profile & benchmark theo từng tag:
  - Profile baseline: [profile_baseline_summary.json](../../results/s1/profile_baseline_summary.json)
  - `baseline`: [bench_baseline.json](../../results/s1/bench_baseline.json) (`train 794.80 img/s`, `infer 1,918.36 img/s`)
  - `workers8_nohelp` *(thay đổi không giúp ích)*: [bench_workers8_nohelp.json](../../results/s1/bench_workers8_nohelp.json) (`train 799.57 img/s`, `infer 1,562.76 img/s` — `0.81×` do 8 worker làm quá tải 2 vCPU Colab)
  - `batch_loader`: [bench_batch_loader.json](../../results/s1/bench_batch_loader.json) (`train 1,641.63 img/s`, `infer 2,797.88 img/s`)
  - `gpu_preproc`: [bench_gpu_preproc.json](../../results/s1/bench_gpu_preproc.json) (`train 2,519.84 img/s`, `infer 7,137.80 img/s`)
  - `amp_nhwc`: [bench_amp_nhwc.json](../../results/s1/bench_amp_nhwc.json) (`train 2,531.24 img/s`, `infer 11,804.23 img/s`, `agreement 0.9965`)

### S2 — Cụm worker

- Dự đoán ban đầu (commit `128b06b` trước khi đo matrix): [predictions.yaml](../../submission/s2/predictions.yaml)
- Báo cáo phân tích S2: [FINDINGS.md](../../submission/s2/FINDINGS.md)
- File export tổng hợp: [results/s2.json](../../results/s2.json)
- Code đã sửa: [demo_spawn.py](../../lab/s2/demo_spawn.py), [executors.py](../../lab/s2/executors.py), [shard.py](../../lab/s2/shard.py), [policy.py](../../lab/s2/policy.py)
- Bằng chứng đo chi tiết:
  - Matrix 12/12 ô: [matrix.json](../../results/s2/matrix.json)
  - Scaling `w1` (`1, 2, 4, 8` process, Amdahl `s ≈ 0.518`): [scale_w1_processes.json](../../results/s2/scale_w1_processes.json)
  - Shard (`6,000` kiện đúng 1 lần, `imbalance = 1.0313×`): [shard.json](../../results/s2/shard.json)
  - So sánh autoscale (`T_cold_s = 0.425s`, seed `1679`): [autoscale_cpu_sim.json](../../results/s2/autoscale_cpu_sim.json) (`p95 = 121s`, `cost = 19,252.6`) vs [autoscale_queue_sim.json](../../results/s2/autoscale_queue_sim.json) (`p95 = 2s`, `slo_viol = 0%`, `cost = 380.0`)

### S3 — Thiết kế scale

- Thiết kế cấu hình chuẩn máy đọc: [design.yaml](../../submission/s3/design.yaml)
- Tài liệu trả lời đủ 8 câu hỏi: [DESIGN.md](../../submission/s3/DESIGN.md)
- Kubernetes manifests:
  - [01-api-gateway.yaml](../../submission/s3/manifests/01-api-gateway.yaml)
  - [02-gpu-inference.yaml](../../submission/s3/manifests/02-gpu-inference.yaml)
  - [03-autoscaler-queue.yaml](../../submission/s3/manifests/03-autoscaler-queue.yaml)

## 4. Quyết định kỹ thuật

- **Giữ nguyên `spawn` và dùng `hashlib.blake2b` thay cho `hash()` ở S2:** Trên Windows, `spawn` khởi động interpreter mới nên `hash()` sinh salt ngẫu nhiên theo process và module chạy top-level sẽ bị lặp vô hạn nếu thiếu guard `__main__`. Đóng gói trong `__main__`, truyền hàm top-level picklable và dùng khóa `parcel_id` + `blake2b` đảm bảo tính đúng tuyệt đối trên mọi hệ điều hành.
- **Đặt `BATCH_SIZE = 64, lr = 0.08` khi tối ưu S1:** Dù batch 128 cho tốc độ train `2,164 img/s`, số bước ít (79 step/epoch) khiến `loss_tail_mean` (`2.285`) vượt trần `1.15×` baseline (`2.173`). Hạ xuống `BATCH_SIZE = 64, lr = 0.08` (157 step/epoch) vừa đạt tốc độ cao hơn (`2,531.24 img/s`, `3.18×`) vừa giữ `loss_tail_mean = 1.8827` tốt hơn cả baseline.
- **Con số bảo vệ trong vấn đáp 2 phút — Số lượng replica GPU tầng `gpu_inference` (`5` GPU Tesla T4):**
  - *Nguồn & đơn vị:* Xuất phát từ tốc độ inference đo ở S1 (`X_gpu_img_s = 11,804.23 ảnh/giây` ở batch `256` trên Tesla T4 trong [results/s1.json](../../results/s1.json)). Khi phục vụ online với SLO `p95 ≤ 200 ms`, micro-batch giảm xuống tối đa `64` (timeout `10 ms`) nên năng lực bền vững chọn bảo thủ là **`X = 3,200 req/s`** mỗi GPU, hệ số sử dụng mục tiêu **`ρ = 0.7`** và tải đỉnh giả định **`λ = 10,000 req/s`** (100 trạm × 100 kiện/s).
  - *Công thức:* `replicas_peak = ceil(10,000 / (3,200 × 0.7)) = ceil(4.464) = 5` GPU.
  - *Khi đầu vào đổi:* Nếu `peak_rps` tăng gấp đôi (`20,000 req/s`) hoặc `ρ` giảm xuống `0.5` để nới biên an toàn latency, số replica cần tăng tuyến tính lên `9–10` GPU; ngược lại nếu giảm micro-batch xuống quá nhỏ (ví dụ batch `8` để giảm latency), `X` giảm mạnh theo đường cong batching khiến số GPU phải tăng dù tổng throughput thấp hơn.

## 5. Khó khăn và cách xử lý

1. **Khác biệt `spawn` và line ending trên Windows:** `demo_spawn.py` và `run_processes` lỗi vì thiếu `if __name__ == "__main__":` và dùng `lambda` không pickle được; đồng thời Windows dễ chuyển LF thành CRLF gây lệch hash [FROZEN.sha256](../../FROZEN.sha256). Đã clone với `-c core.autocrlf=false`, sửa đúng 2 file S2 theo contract và kiểm tra `FROZEN_BAD: []`.
2. **Lỗi hội tụ loss khi tăng batch quá lớn ở S1:** Lần thử đầu với `BATCH_SIZE = 128` làm `loss_tail_mean` lên `2.349` (`batch_loader`) và `2.285` (`amp_nhwc`), rớt guard `1.15×` của grader. Đã phát hiện qua `grade`, chỉnh lại `BATCH_SIZE = 64, lr = 0.08`, đo lại trên Colab T4 và cập nhật đầy đủ các tag liên quan.
3. **Nghẽn cổ chai sai hướng khi tăng `NUM_WORKERS = 8`:** Ban đầu kỳ vọng nhiều worker hơn sẽ hết `7.6 ms` chờ dữ liệu, nhưng thực tế trên Colab 2 vCPU lại làm inference tụt xuống `0.81×`. Kết quả này giúp nhận ra cần chuyển tiền xử lý ảnh `uint8` sang GPU thay vì thêm process CPU.

## 6. Tự đánh giá

- **Đối chiếu tiến độ & tự kiểm:**
  - `py -3.11 run.py status`: **`14/14`** hạng mục đạt (CP1–CP5 đầy đủ).
  - `py -3.11 run.py s3 check`: **`19/19 checks pass`**.
  - `py -3.11 run.py grade`: **`67/67 scripted`** (`25/25` S1 + `30/30` S2 + `12/12` S3) — lưu ý đây là ước tính phần chấm script công khai, còn **33 điểm TA chấm nội dung (`J`) + vấn đáp 2 phút** và bài chấm chính thức sẽ chạy thêm seed ẩn cho `policy_queue`.
  - `FROZEN.sha256`: **0 file vi phạm**.
- **Sử dụng công cụ AI:** Có sử dụng trợ lý AI (Antigravity / Gemini) trong quá trình thiết lập môi trường Git/Colab, gợi ý cấu trúc code tối ưu `lab/s1/pipeline.py`, cài đặt `lab/s2/*`, kiểm tra tính nhất quán `submission/s3/design.yaml` và rà soát đối chiếu số liệu báo cáo. Toàn bộ các phép đo GPU đều chạy trực tiếp trên Google Colab Tesla T4, toàn bộ phép đo S2 và kiểm tra `grade`/`s3 check` đều chạy trực tiếp trên laptop Windows và đối chiếu khớp với commit trong repo.

## 7. Tài liệu tham khảo

- Tài liệu hướng dẫn chính thức trong repo: [docs/s1-gpu.md](../../docs/s1-gpu.md), [docs/s2-cluster.md](../../docs/s2-cluster.md), [docs/s3-design.md](../../docs/s3-design.md).
- PyTorch Automatic Mixed Precision (`torch.amp`) & `channels_last` Memory Format: https://pytorch.org/docs/stable/amp.html
- Python `multiprocessing` (`spawn` context) & `asyncio.Semaphore`: https://docs.python.org/3.11/library/multiprocessing.html
- KEDA Redis ScaledObject & Kubernetes Probes: https://keda.sh/docs/latest/scalers/redis/
