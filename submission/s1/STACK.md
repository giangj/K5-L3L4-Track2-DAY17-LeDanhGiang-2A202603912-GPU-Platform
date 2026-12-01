# Stack GPU · S1 (`results/env.json`)

> Nguồn số liệu: [results/env.json](../../results/env.json) đo trực tiếp trên Google Colab (T4 GPU) cho học viên **Lê Danh Giang (`2A202603912`)**.

## 1. Chuỗi từ phần cứng đến framework

```text
[Phần cứng GPU]   NVIDIA Tesla T4 · 15,360 MiB VRAM · Turing sm_75 (capability [7, 5], có FP16 Tensor Cores)
                  Host: Linux 6.6.159+ (x86_64) · 2 vCPU · Python 3.13.16
        │
        ▼
[Kernel Driver]   NVIDIA Driver 580.82.07 (giao tiếp nhân OS ↔ GPU qua libcuda.so)
        │
        ▼
[CUDA Runtime]    CUDA 13.0 (`torch_cuda: 13.0`, tương thích ngược với driver 580.82.07)
        │
        ▼
[Thư viện DL]     cuDNN 92800 (9.2.8) — các kernel conv2d tối ưu cho FP32 & FP16 Tensor Cores
        │
        ▼
[Framework]       PyTorch 2.14.1+cu130 (`cuda_available: true`) chạy `lab/s1/pipeline.py`
```

## 2. Trả lời hai câu hỏi kiến trúc

1. **Một wheel PyTorch build cho CUDA mới hơn mức driver hỗ trợ sẽ báo lỗi gì, và lỗi đó nằm ở tầng nào?**
   - **Lỗi gặp phải:** `RuntimeError: The NVIDIA driver on your system is too old (found version ...). Please update your GPU driver...` (hoặc ở tầng C/CUDA là `cudaErrorInsufficientDriver`).
   - **Tầng xảy ra lỗi:** Nằm ở **ranh giới giữa CUDA Runtime (đi kèm trong wheel PyTorch, `libcudart`) và NVIDIA Kernel/User Driver (`libcuda.so`)**. CUDA Runtime mới yêu cầu API/ABI tối thiểu từ driver; khi driver máy chủ cũ hơn mức tối thiểu đó, driver từ chối khởi tạo context GPU ngay lúc gọi `torch.cuda.is_available()` hoặc `.to("cuda")`.

2. **Một image chỉ build cho `sm_90` (Hopper H100) chạy trên GPU của bạn (`sm_75` — Tesla T4) sẽ ra sao?**
   - **Hiện tượng:** Khi chạy bất kỳ phép toán CUDA nào trên tensor GPU sẽ văng lỗi `RuntimeError: CUDA error: no kernel image is available for execution on the device`.
   - **Nguyên nhân:** Tesla T4 thuộc kiến trúc Turing (`capability [7, 5]` → `sm_75`). Nếu binary/image chỉ biên dịch mã máy SASS cho `sm_90` và **không** nhúng PTX trung gian để JIT compile xuống `sm_75`, driver trên T4 không tìm thấy kernel hợp lệ để thực thi.
