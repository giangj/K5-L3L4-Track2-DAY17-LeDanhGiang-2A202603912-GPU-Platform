# Phân tích thực nghiệm cụm trên laptop · S2

> Học viên: **Lê Danh Giang (`2A202603912`)** · Máy đo: Windows, `Intel Core i3-7020U` (**2 nhân vật lý / 4 luồng**), Python `3.11.9` · Dữ liệu tổng hợp: [results/s2.json](../../results/s2.json).

## 1. Dự đoán trước khi đo vs Kết quả Matrix (`n_workers = 4`)

File [predictions.yaml](predictions.yaml) được lưu và commit ở mốc `128b06b` **trước** khi chạy `python run.py s2 matrix` ([matrix.json](../../results/s2/matrix.json)).

| Workload | Bản chất | Mode | Dự đoán | Đo thực tế | Thời gian (s) | Giải thích chênh lệch |
|---|---|---|---:|---:|---:|---|
| `w1` (seq `7.52s`) | Python thuần, giữ GIL | `threads` | `1.00×` | `1.45×` | 5.18s | Khớp bản chất bị GIL khóa; giá trị đo `1.45×` cao hơn `1.0×` do biến động xung nhịp/turbo CPU giữa lượt `sequential` chạy đầu tiên và các lượt sau, không phải do song song hóa thật sự. |
| `w1` (seq `7.52s`) | Python thuần, giữ GIL | `processes` | `2.20×` | `2.00×` | 3.77s | Rất sát dự đoán: 4 process vượt qua GIL nhưng máy chỉ có **2 nhân vật lý** (4 luồng HT) và tốn thêm overhead `spawn` nên đạt ~2.00×. |
| `w1` (seq `7.52s`) | Python thuần, giữ GIL | `async` | `1.00×` | `1.46×` | 5.16s | Chạy đồng bộ trong event loop đơn luồng (tương đương `sequential`); mức `1.46×` phản ánh dao động nhiệt/xung CPU như `threads`. |
| `w2` (seq `10.19s`) | `hashlib.sha256` bằng C, nhả GIL | `threads` | `2.50×` | `1.85×` | 5.51s | Đoán hơi cao vì tính theo 4 luồng logic, thực tế 2 nhân vật lý + băng thông bộ nhớ/cache cho `160 MB` giới hạn mức tăng tối đa quanh `1.85×`. |
| `w2` (seq `10.19s`) | `hashlib.sha256` bằng C, nhả GIL | `processes` | `2.30×` | `1.67×` | 6.11s | Đúng xu hướng chậm hơn `threads` (`1.67×` < `1.85×`) vì ngoài giới hạn 2 nhân còn mất thêm chi phí khởi tạo `spawn` và pickle. |
| `w2` (seq `10.19s`) | `hashlib.sha256` bằng C, nhả GIL | `async` | `1.00×` | `0.85×` | 11.94s | Chặn event loop và tốn thêm overhead coroutine nên chậm hơn cả chạy tuần tự. |
| `w3` (seq `6.62s`) | Socket IO-bound 60 ms | `threads` | `3.80×` | `4.24×` | 1.56s | Sát dự đoán: 4 thread cùng chờ IO mạng song song, gần chạm ngưỡng lý tưởng `4×` (chênh nhẹ do thời gian chờ socket của lượt `sequential` dài hơn chút). |
| `w3` (seq `6.62s`) | Socket IO-bound 60 ms | `processes` | `3.00×` | `2.87×` | 2.30s | Rất sát dự đoán: chạy được 4 luồng IO đồng thời nhưng mất ~`0.7s` chi phí khởi tạo 4 process `spawn`. |
| `w3` (seq `6.62s`) | Socket IO-bound 60 ms | `async` | `3.90×` | `3.86×` | 1.72s | Gần như trùng khớp dự đoán (`3.86×` vs `3.90×`): `asyncio.Semaphore(4)` chồng lấp thời gian chờ socket với overhead rất nhỏ. |

## 2. Đường cong Scaling (`w1`, `processes`) và định luật Amdahl

Từ [scale_w1_processes.json](../../results/s2/scale_w1_processes.json):

| Số process (`n`) | Thời gian (s) | Speed-up `S(n)` | Hiệu suất `S(n)/n` |
|---:|---:|---:|---:|
| 1 | 6.36s | `1.00×` | 100% |
| 2 | 4.02s | `1.58×` | 79% |
| 4 | 3.74s | `1.70×` | 43% |
| 8 | 4.42s | `1.44×` | 18% |

- Fit bình phương tối thiểu cho $S(n) = \frac{1}{s + (1 - s)/n}$ qua `n = 1, 2, 4, 8` thu được **`s ≈ 0.518`** (~**51.8%** thời gian/chi phí không thể song song hóa).
- **Ý nghĩa:**
  - Trên máy 2 nhân vật lý (4 luồng), chi phí `spawn` process, pickle/IPC và phần tuần tự chiếm tỷ trọng lớn; khi `n` vượt số nhân vật lý (`n = 8`), hiện tượng oversubscription + tranh chấp cache/context-switch làm tốc độ **tụt ngược** từ `1.70×` (`3.74s`) xuống `1.44×` (`4.42s`).
  - Hệ quả thiết kế sang S3: không bao giờ scale mù quáng số worker Python CPU-bound vượt quá số nhân vật lý thực tế.

## 3. Chia dữ liệu (`shard`) và so sánh chính sách Autoscale (`cpu` vs `queue`)

### Chia dữ liệu (`lab/s2/shard.py`, [shard.json](../../results/s2/shard.json))
- **2 lỗi của bản starter:** (1) `shard_key` chỉ lấy mã kho (`"HCM"` chiếm 45% số kiện) gây lệch tải; (2) `hash(key)` trong Python có random `PYTHONHASHSEED` khác nhau giữa các process `spawn`, dẫn tới kiện bị xử lý trùng hoặc bỏ sót.
- **Sau khi sửa** (`shard_key` trả về toàn bộ `parcel_id`, `shard_of` băm bằng `hashlib.blake2b`): **`6,000/6,000`** kiện được xử lý **đúng 1 lần** (`duplicates = 0`, `missing = 0`), phân bố đều qua 4 rank (`1525 / 1447 / 1481 / 1547`), **`imbalance = 1.0313×`** (≤ ngưỡng `1.25×`).

### So sánh `policy_cpu` vs `policy_queue` (seed học viên `1679`, `T_cold_s = 0.425s` từ `results/s1.json`)

| Chỉ số | `policy_cpu` ([autoscale_cpu_sim.json](../../results/s2/autoscale_cpu_sim.json)) | `policy_queue` ([autoscale_queue_sim.json](../../results/s2/autoscale_queue_sim.json)) | Chênh lệch / Nhận xét |
|---|---:|---:|---|
| `p95_wait_s` | **121.0 s** | **2.0 s** | Giảm **60.5×** độ trễ đuôi |
| `slo_violation_rate` (> 2s) | **91.86%** | **0.00%** | Không còn vi phạm SLO |
| `worker_seconds` | 204.0 | 380.0 | Tốn thêm `176` worker-s để mở rộng khi có burst |
| `late_task_seconds` | 95,243.0 | **0.0** | Triệt tiêu hoàn toàn thời gian chờ quá SLO |
| Tổng `cost` (`ws + 0.2 × late`) | **19,252.6** | **380.0** | `policy_queue` rẻ hơn **50.7×** |
| `scale_changes` | 0 | 6 | `cpu` bị kẹt ở 1 worker suốt chu kỳ |

- **Vì sao `policy_cpu` thất bại trên workload IO-bound:** Khi worker bận 100% chờ IO mạng (`CPU_PER_BUSY = 0.15`), mức CPU tối đa chỉ đạt **15%**, thấp hơn nhiều ngưỡng mục tiêu `60%` của HPA nên `policy_cpu` **không bao giờ scale up** dù hàng đợi phình lên tới > 1,000 kiện.
- **Cách `policy_queue` giải quyết & tổng quát hóa:** Dựa trên độ dài hàng đợi `waiting`, tốc độ đến ước lượng theo EMA (`rate_ema`), xu hướng tăng (`slope × lead_s` có tính `cold_s`) và giữ cửa sổ chống tắt worker quá sớm (`cooldown`) để không mất lại chi phí cold start. Trên 6 cặp seed công khai của bộ chấm (`cold_s = 10s` và `40s`), `policy_queue` đạt **`0.55×–0.83×`** chi phí tham chiếu (yêu cầu `≤ 1.25×`).
