# LogiX-VN Parcel Image Classifier (100× Scale)

> Tài liệu thiết kế kiến trúc mở rộng 100× tương ứng với [design.yaml](design.yaml). Học viên: **Lê Danh Giang (`2A202603912`)**.

## 1. Ứng dụng và tải
- **Ứng dụng:** Phân loại ảnh kiện hàng theo thời gian thực (ResNet-18, 10 lớp, đầu vào ảnh camera 32×32 resize 64×64) cho **100 trạm phân loại** của LogiX-VN (mở rộng 100× từ 1 trạm đơn lẻ).
- **Luồng mỗi request:** Camera băng chuyền chụp ảnh → `api_gateway` kiểm tra kích thước/header và đẩy vào hàng đợi Redis → `gpu_inference` gom micro-batch, resize + normalize trên GPU, chạy ResNet-18 FP16 `channels_last` → trả nhãn làn phân loại cho PLC băng chuyền.
- **Tải & SLO (giả định và cơ sở):**
  - `peak_rps = 10,000 req/s` (100 trạm × 100 kiện/giây trong khung giờ cao điểm flash-sale); tải trung bình `2,000 req/s` → `peak_to_avg = 5×`.
  - `slo_p95_ms = 200 ms`: kiện hàng di chuyển trên băng chuyền tốc độ ~1.5 m/s, cần có quyết định gạt làn trong < 200 ms.

## 2. Nút thắt nằm ở đâu, và bạn biết bằng cách nào
- **Bằng chứng từ S1 (Tesla T4, `results/s1.json`):**
  - Baseline FP32 với `BATCH_SIZE = 16`, resize PIL trên CPU chỉ đạt `1,918 img/s` inference (`795 img/s` train), profile cho thấy `7.6 ms/step` (~27%) chờ dữ liệu CPU và `20.9 ms/step` (~73%) tính FP32 + chuyển tensor.
  - Sau khi chuyển tiền xử lý `uint8` lên GPU + bật FP16 Tensor Cores (`amp_nhwc`), throughput inference đạt **`12,844.59 img/s`** (gấp `6.70×` baseline) ở batch 256 (`p95 = 12.87 ms`, `T_cold_s = 0.549 s`).
- **Bằng chứng từ S2 (`results/s2.json`):**
  - Với tác vụ IO-bound (`w3`), `threads` (`4.24×`) và `async` (`3.86×`) scale gần tuyến tính theo concurrency, còn `policy_cpu` giữ 1 worker khiến `p95 wait = 121 s` (`cost = 19,252.6`), trong khi `policy_queue` giảm xuống **`p95 wait = 2 s`** (`0%` vi phạm SLO, `cost = 380.0`).
  - Đường scaling Python thuần (`w1`) có phần tuần tự `s ≈ 0.518` (tăng quá 4 process trên CPU 2 nhân bị giảm hiệu suất từ `1.70×` xuống `1.44×`) → không để `api_gateway` làm decode/resize ảnh bằng Python thuần khi không cần thiết, mà đẩy `uint8` thẳng sang GPU worker.

## 3. Sizing
- **Phân biệt throughput offline S1 vs online S3:** `12,844.59 img/s` ở S1 đo với batch lớn `256` liên tục. Để giữ SLO `p95 <= 200 ms` khi micro-batch nhỏ hơn (tối đa 64 ảnh hoặc timeout `10 ms`), ta chọn mức bảo thủ **`X = 3,200 req/s`** (~25% đỉnh offline T4) với `ρ = 0.7`.

| Tầng | Bound | `λ·share` (req/s) | `X` (req/s) | `ρ` | `replicas_peak = ⌈λ/(X·ρ)⌉` | `W` (s) | `L = λW` | `replicas_min` |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| `api_gateway` | IO | 10,000 | 1,000 | 0.7 | **15** | 0.02 | **200** | 3 |
| `gpu_inference` | GPU | 10,000 | 3,200 | 0.7 | **5** | 0.04 | **400** | 2 |

- **Headroom cold start (`λ · T_cold`):**
  - Thời gian nạp model + warmup FP16 đo ở S1 là `0.549 s`, cộng thêm thời gian khởi động pod/container trên cụm thực tế `T_cold ≈ 15 s`.
  - Ở tải trung bình `2,000 req/s`, trong `15 s` khởi động pod mới có `λ · T_cold = 30,000` request đổ vào hàng đợi; duy trì `replicas_min = 2` (năng lực `6,400 req/s`) giúp hấp thụ trọn tải bình thường và các đợt tăng nhẹ mà không chờ cold start.

## 4. Kiến trúc
```mermaid
flowchart LR
  Cam["100 Trạm Camera<br/>(peak 10,000 req/s)"] --> GW["Tier 1: api_gateway<br/>Deployment (3..15 pods)<br/>Scale: concurrency"]
  GW --> Q["Redis Queue<br/>(parcel_infer_queue)"]
  Q --> KEDA["KEDA ScaledObject<br/>Signal: queue_depth (160/pod)<br/>Cooldown: 30s"]
  KEDA -.scale 2..6.-> GPU["Tier 2: gpu_inference<br/>Deployment (2..5 T4 pods)<br/>FP16 + channels_last"]
  GPU --> PLC["Kết quả gạt làn<br/>SLO p95 <= 200 ms"]
```
- **Tín hiệu scale:** `api_gateway` scale theo `concurrency` (IO-bound); `gpu_inference` scale theo `queue_depth` (KEDA Redis `listLength: 160`) thay vì CPU vì chứng minh ở S2 cho thấy CPU metric bị mù trước hàng đợi IO/GPU (`p95 wait = 121 s` vs `2 s`).

## 5. GPU: loại nào, bao nhiêu, chia sẻ thế nào
- **Loại & số lượng:** `Tesla T4 (16 GB VRAM)` với FP16 Tensor Cores, `1 GPU/replica`, tối thiểu `2` GPU (off-peak) và tối đa `5` GPU tại đỉnh `10,000 req/s` (dự phòng max `6` trong `ScaledObject`).
- **Chế độ chia sẻ (`dedicated`):** Chọn dedicated 1 T4 mỗi replica vì ở tải đỉnh mỗi pod gánh ~`2,000–3,200 req/s`, việc dùng time-slicing hay MPS sẽ làm tăng nhiễu đuôi latency p95 và rủi ro vượt SLO 200 ms. Nếu dùng chung cluster với team training khác, áp dụng **Kueue** cấp `ResourceQuota` cứng tối thiểu `5` T4 cho inference production (ưu tiên cao, không bị preempt).

## 6. Manifest
Ba file Kubernetes manifest đặt trong [manifests/](manifests/):
- [01-api-gateway.yaml](manifests/01-api-gateway.yaml): `Deployment` + `Service` cho tầng `api_gateway` với giới hạn kích thước ảnh đầu vào và `readinessProbe`.
- [02-gpu-inference.yaml](manifests/02-gpu-inference.yaml): `Deployment` + `Service` yêu cầu nguyên `nvidia.com/gpu: 1`, `startupProbe` và `readinessProbe` (`/readyz` chỉ đạt sau khi nạp weight và warmup FP16 xong).
- [03-autoscaler-queue.yaml](manifests/03-autoscaler-queue.yaml): `ScaledObject` (KEDA scale theo độ dài hàng đợi Redis, `minReplicaCount: 2`, `maxReplicaCount: 6`, `cooldownPeriod: 30s`) + `PodDisruptionBudget` (`minAvailable: 1`).

## 7. Khi nó hỏng
1. **Flash-sale burst tăng 3× trong < 15 s (vượt tốc độ cold start pod mới ~15 s):**
   - *Phát hiện:* `queue_depth > 350` hoặc `queue_wait_p95 > 120 ms` trong 2 chu kỳ 5 s liên tiếp.
   - *Phản ứng:* Giữ sẵn `replicas_min = 2` (headroom > tải trung bình), KEDA pre-scale theo hàng đợi, đồng thời giới hạn `MICRO_BATCH_TIMEOUT_MS = 10 ms` để xả bớt kiện tràn sang làn kiểm tra dự phòng thay vì nghẽn toàn bộ băng chuyền.
2. **Camera trạm gửi ảnh lỗi / dung lượng quá lớn gây lỗi decode hoặc CUDA OOM:**
   - *Phát hiện:* `parcel_decode_errors_total` hoặc `gpu_worker_oom_restarts_total` tăng, tỷ lệ HTTP 4xx/5xx > `0.5%`.
   - *Phản ứng:* `api_gateway` chặn ảnh vượt `256 KB` hoặc sai định dạng trước khi đẩy vào queue, đẩy frame lỗi vào DLQ để kiểm tra thiết bị trạm, còn pod GPU lỗi tự bị `readinessProbe` ngắt traffic và khởi động lại.
3. **Mất ánh sáng hoặc lệch góc camera làm giảm độ tin cậy dự đoán:**
   - *Phát hiện:* Tỷ lệ mẫu có `max_softmax_prob < 0.65` trong cửa sổ 5 phút vượt `5%` tại một trạm.
   - *Phản ứng:* Đẩy kiện không chắc chắn sang làn kiểm thủ công, cảnh báo bảo trì camera trạm và kiểm tra mô hình shadow trước khi rollback.

## 8. Chi phí và một phương án rẻ hơn
- **Chi phí phương án chính (Tesla T4 dedicated, đơn giá `$0.53/GPU-giờ`):**
  - Mức tối thiểu (`2` GPU × 24h): `48 GPU-giờ/ngày` (~`$25.44/ngày`).
  - Mức đỉnh (quy đổi nếu chạy `5` GPU × 24h): `120 GPU-giờ/ngày` (~`$63.60/ngày`); thực tế theo hệ số `peak_to_avg = 5×` chạy trung bình ~2–3 GPU → **~$0.0002 cho mỗi 1,000 request** (ở đỉnh 5 GPU xử lý 36 triệu req/giờ tốn `$2.65/giờ` ≈ `$0.000074/1k req`).
- **Phương án rẻ hơn & cái giá phải trả:**
  - Dùng **2× T4 chia sẻ qua NVIDIA MPS hoặc L4/Spot GPU + tắt `minReplicaCount = 1` ở khung giờ đêm**: giảm được ~40–50% chi phí GPU-giờ nhàn rỗi (`~24 GPU-giờ/ngày`).
  - **Cái giá phải trả:** Khi có burst bất ngờ lúc khuya hoặc khi dùng chung GPU bằng MPS, p99 latency tăng do tranh chấp SM/bộ nhớ và thời gian chờ pod Spot/cold start (~15–30 s) có thể làm vượt SLO 200 ms trong 15 s đầu của sóng tải.
