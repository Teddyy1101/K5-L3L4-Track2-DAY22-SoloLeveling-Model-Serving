# LAB 22 · Phục vụ Trợ lý Vận hành LogiX-VN trên laptop

Nhóm 1 người: Nguyễn Huy Thứ - 2A202603356

**Máy đo.** Windows 11 x64, Intel Core i5-11400H, 15,77 GiB RAM hệ thống ghi nhận, NVIDIA GeForce RTX 3050 Laptop GPU 4 GiB, driver 610.62.

**Engine.** llama.cpp 1.1.1-dev build b12977, commit `1579b0254`, backend Vulkan giới hạn ở RTX 3050 bằng `GGML_VK_VISIBLE_DEVICES=0`. Python 3.12.16. [Bản phát hành llama.cpp](https://github.com/ggml-org/llama.cpp/releases/tag/b12977)

**Model.** Qwen3-0.6B thuộc tier smoke. Bản GGUF F16 từ Ollama cung cấp logits nền và trọng số gốc để tạo cả Q8_0 lẫn Q4_K_M bằng `llama-quantize` b12977. Đã đối chiếu SHA-256 của F16 với manifest (`bc2421370aa09f86eedd8e57e5b5ff3d1200f4638623c749c2ec820c3b5bff97`). [Nguồn model Qwen3-0.6B F16](https://ollama.com/library/qwen3:0.6b-fp16)

## Đăng ký trước phép đo

Ngày 08/12/2026, giờ Việt Nam. Ngưỡng gate được lưu trong `submission/gate.json`.

- **Thứ tự prompt.** Dự đoán A có TTFT trung vị thấp hơn B ít nhất 5 lần sau warm-up. A tái sử dụng gần hết khối cố định. Đặt giờ ở đầu làm điểm phân kỳ xuất hiện sớm trong B. Dự đoán reuse 256 không khôi phục được phần lớn prefix khi token giờ thay đổi.
- **Sweep.** SLO là TTFT p95 ≤ 2 s và p95 của ITL trung bình mỗi request ≤ 100 ms. Knee là rate lớn nhất trong dãy tăng dần còn đáp ứng cả hai ngưỡng, hàng chờ ổn định và không có lỗi. Dự đoán 2 slot đạt knee cao nhất nhờ batch decode, còn 4 slot có thể tăng ITL.

## Khuyến nghị

Dùng **llama.cpp b12977 Vulkan, Qwen3-0.6B-Q8_0, 2 slot**, với khối system và tool cố định đặt đầu prompt. Ở knee bảo thủ **1,323 request/s**, cấu hình này đạt **1,289 request/s goodput**, TTFT p95 **0,401 s** và ITL p95 **25,8 ms**. Q8_0 qua gate với mean KLD 0,000991, top-1 97,059% và 23/30 câu tiếng Việt.

Cả ba cấu hình có cùng knee theo quy tắc dừng ở lần trượt đầu. Trong số đó, 2 slot giảm TTFT so với 1 slot tại knee và có goodput cao nhất khi thử tải cao hơn. Phép đo tại 3,307 request/s đạt cả hai ngưỡng với 2 slot, nhưng dãy tải đã trượt tại 1,984 request/s nên dùng 1,323 request/s làm mức khuyến nghị.

| | Giá trị | Lấy từ |
|---|---|---|
| Bản quant khuyến nghị | Qwen3-0.6B-Q8_0.gguf | `results/quant.json` |
| Số slot (-np) | 2 | `results/sweep.json` |
| Rate thử cao nhất đạt SLO (req/s) | 3,307 | Điểm đo của 2 slot trong `results/sweep.json` |
| Knee bảo thủ dùng để khuyến nghị (req/s) | 1,323 | `knee_rate` trong `results/sweep.json` |
| SLO đã ghi trước khi đo | TTFT p95 ≤ 2 s · ITL p95 ≤ 100 ms | Mục đăng ký trước phép đo |

## 1 · KV calculator

Với attention GQA của Qwen3, số byte cho mỗi token KV bằng `2 × số lớp × số KV head × head_dim × byte mỗi phần tử`. Hệ số 2 tính cả K và V. Với f16, mỗi phần tử dùng 2 byte. Với q8_0, mỗi block 32 phần tử dùng 34 byte, gồm 32 byte dữ liệu và 2 byte scale.

| Config | Số lớp | KV heads | Head dim | f16 B/token | f16 MiB tại 4.096 token |
|---|---:|---:|---:|---:|---:|
| Qwen3-0.6B | 28 | 8 | 128 | 114.688 | 448 |
| Qwen3-1.7B | 28 | 8 | 128 | 114.688 | 448 |
| Qwen3-4B | 36 | 8 | 128 | 147.456 | 576 |
| Qwen3-8B | 36 | 8 | 128 | 147.456 | 576 |
| Qwen3-14B | 40 | 8 | 128 | 163.840 | 640 |

| Kiểu KV trên Qwen3-0.6B-Q4_K_M | Tính (MiB) | Server (MiB) | Lệch |
|---|---:|---:|---:|
| f16 | 448,00 | 448,00 | 0,00% |
| q8_0 | 238,00 | 238,00 | 0,00% |

Đo với `-c 4096 -np 1 -v`, lấy lần cấp phát thật sau lượt thử bố trí bộ nhớ của llama.cpp. Ở phép thử này q8_0 giảm 210 MiB KV (46,9%). Kích thước này chỉ tính bộ đệm K/V. Hàm từ chối các kiến trúc hybrid, MLA và các config dùng sliding window vì chúng có quy tắc bộ nhớ khác. [Số đo KV](../results/kv.json)

## 2 · Thứ tự prompt

Đo trên Qwen3-0.6B-Q4_K_M, một slot, context 8.192, tối đa 8 token đầu ra. Mỗi biến thể có một lượt warm-up và 20 lượt tính điểm. Tắt bộ cache prompt trong RAM bằng `--cache-ram 0` để đo trực tiếp cache KV trong slot.

| Biến thể | TTFT trung vị (ms) | `cache_n` trung vị | `prompt_n` trung vị |
|---|---:|---:|---:|
| A, khối cố định trước, reuse 0 | 37 | 2.990 | 42 |
| B, giờ trước, reuse 0 | 522 | 14 | 3.018 |
| B, giờ trước, reuse 256 | 539 | 14 | 3.018 |

A có TTFT trung vị thấp hơn B ở reuse 0 khoảng 14 lần và tính lại ít hơn 2.976 token. Cả hai điểm đều khớp dự đoán. Ở b12977, khi gặp token khác, vòng tìm chunk tăng con trỏ bên cache cũ và giữ vị trí ở prompt mới. Token giờ mới ở đầu làm mẫu so khớp dừng sớm, nên B với reuse 256 vẫn chỉ lấy trung vị 14 token từ cache. Chênh TTFT giữa hai phép đo B khoảng 17 ms, trong khi số cache trung vị giống nhau. [Số đo prompt](../results/prompt_order.json), [vòng so khớp trong llama.cpp](https://github.com/ggml-org/llama.cpp/blob/b12977/tools/server/server-context.cpp#L3786-L3825)

Với thử nghiệm bỏ ghi chú ở đầu (`--trim-demo`), TTFT của lượt sau khi cắt giảm từ 427 ms với reuse 0 xuống 168 ms với reuse 256. Server lấy 3.002 token từ cache ở reuse 256 và tính lại 1 token. Mỗi biến thể trim chỉ có một cặp lượt.

![TTFT theo lượt](../results/prompt_order.svg)

## 3 · Quant ladder và gate

Ngưỡng ghi trong `submission/gate.json` trước benchmark là mean KLD ≤ 0,05, trùng token top-1 ≥ 90%, và điểm tiếng Việt giảm tối đa 5 điểm phần trăm so với F16. Trên 30 câu, ngưỡng giảm điểm này cho phép mất một câu so với F16. [Ngưỡng đã đăng ký](gate.json)

`llama-bench` đo prefill 512 và decode 128 token, 5 lần lặp mỗi bản. Cửa 1 dùng logits F16 từ cùng model gốc trên 8 chunk × 512 token của văn bản LogiX. Cửa 3 chấm 30 task mỗi bản, greedy (`temperature 0`), tối đa 32 token đầu ra. Không có lỗi khi chạy 90 task.

| Bản | GiB | tg128 (token/s ± SD) | pp512 (token/s ± SD) | Mean KLD | Top-1 | PPL / F16 | Tiếng Việt | Gate |
|---|---:|---:|---:|---:|---:|---:|---:|---|
| Qwen3-0.6B-Q4_K_M | 0,45 | 157,8 ± 7,7 | 8.515 ± 1.342 | 0,062124 | 85,245% | 1,04300 | 17/30 | Trượt cửa 1 và 3 |
| Qwen3-0.6B-Q8_0 | 0,75 | 129,5 ± 5,8 | 8.267 ± 546 | 0,000991 | 97,059% | 0,99976 | 23/30 | Qua |
| Qwen3-0.6B-F16 | 1,41 | 109,5 ± 2,0 | 7.285 ± 934 | ≈ 0 | 100,000% | 0,99999 | 22/30 | Qua, bản tham chiếu |

So với F16, decode nhanh hơn 18% ở Q8_0 và 44% ở Q4_K_M. Prefill trung bình cũng tăng 13% và 17% theo thứ tự đó. Độ lệch chuẩn của prefill lên tới 1.342 token/s và các khoảng mean ± SD chồng lấn, nên kết quả prefill kém rõ hơn decode. KLD khi so F16 với chính nó được in là −0,000008, xấp xỉ 0 ở độ chính xác của phép tính.

Q4_K_M vượt ngưỡng KLD, thấp hơn ngưỡng top-1 và mất 5 câu so với F16 (16,67 điểm phần trăm). Q8_0 vượt qua cả hai cửa bắt buộc và có decode nhanh nhất trong hai bản qua gate. Q8_0 hơn F16 một câu, mức chênh nhỏ đối với bộ 30 câu. [Số đo quant](../results/quant.json)

![Quant ladder](../results/quant.svg)

## 4 · Knee

Sweep dùng Qwen3-0.6B-Q8_0 và prompt A với prefix chung. Hai vòng warm-up gửi vào từng slot chỉ định, sau đó đo một request đơn để chọn dãy rate; request đơn ở `-np 1` hoàn tất trong khoảng 0,38 s. Mỗi mức gửi 20 request theo lịch open-loop với khoảng cách lấy mẫu từ phân phối mũ, seed 22, rồi co giãn cả lịch cho đúng rate. Tất cả request sinh 32 token với `ignore_eos`. Dùng context 4.096 token mỗi slot và tắt cache prompt trong RAM.

Knee dùng cả TTFT p95 và ITL p95 theo ngưỡng đã đăng ký. Starter ước lượng hàng chờ ổn định bằng tỉ lệ request hoàn tất so với rate gửi, có trừ thời gian xử lý phần tải còn lại sau lượt đến cuối. Goodput đếm số request riêng lẻ đạt cả ngưỡng TTFT và ngưỡng ITL trung bình rồi chia cho thời gian chạy.

Mỗi ô dưới đây ghi **TTFT p95 (s) / ITL p95 (ms)**. Dấu † chỉ điểm bị đánh dấu hàng chờ tăng theo tiêu chí của starter. Dấu — là mức bỏ qua sau khi dừng dãy tải tự chọn. Tất cả 300 request được đo đều hoàn tất.

| Rate (req/s) | 1 slot | 2 slot | 4 slot |
|---:|---:|---:|---:|
| 1,323 | 0,61 / 16,2 | 0,40 / 25,8 | 0,14 / 46,5 |
| 1,984 | 2,78 / 15,7 | 5,38 / 93,9† | 5,28 / 193,5 |
| 2,645 | 1,27 / 12,6 | 0,88 / 20,4 | 3,99 / 101,7† |
| 3,307 | 2,26 / 13,1† | 1,13 / 25,5 | 2,16 / 133,9† |
| 3,968 | 3,27 / 18,0† | 2,64 / 29,3† | — |
| 5,291 | — | 3,76 / 54,4† | — |

| Slot | Rate thử cao nhất đạt SLO và ổn định (req/s) | Knee bảo thủ (req/s) | Goodput tại knee bảo thủ (req/s) | Goodput cao nhất đã đo (req/s) |
|---:|---:|---:|---:|---:|
| 1 | 2,645 | 1,323 | 1,289 | 2,178 tại rate 2,645 |
| 2 | 3,307 | 1,323 | 1,289 | 2,636 tại rate 3,307 |
| 4 | 1,323 | 1,323 | 1,270 | 1,270 tại rate 1,323 |

Dự đoán 2 slot có knee bảo thủ cao nhất chưa được xác nhận vì cả ba đều trượt ở 1,984 request/s. Ở tải 1,323 request/s, ITL p50 tăng từ 11,1 lên 15,4 rồi 26,7 ms khi tăng số slot. Với 4 slot, ITL p95 vượt 100 ms ở cả ba mức cao hơn đã đo. [Số đo sweep](../results/sweep.json)

![Knee](../results/sweep.svg)

## Giới hạn

- Đo trên Qwen3-0.6B để vừa tài nguyên máy và tự tạo logits 16 bit. Knee và thứ tự các quant có thể đổi với Qwen3-8B hoặc backend khác.
- Chạy tải cục bộ qua loopback và làm nóng prefix của các slot. Cấu hình lạnh, prefix riêng và độ trễ mạng của người dùng có thể làm TTFT cao hơn.
- Mỗi điểm tải có 20 request và dùng một seed. TTFT p95 là mẫu đứng thứ 19 trong dãy tăng dần. Một vài request chậm có thể đổi kết luận tại một rate gần ngưỡng.
- Không kiểm soát tải nền hay nhiệt độ trong suốt phép đo. Một số thời điểm kiểm tra thấy nhiệt độ GPU khoảng 79–88 °C.
- KLD dùng văn bản tổng hợp của LogiX và cửa tiếng Việt có 30 câu. Cửa 2 về context dài chưa đo. Chênh một câu tương ứng 3,33 điểm phần trăm.

## Tái lập

Chạy từ gốc repo bằng PowerShell và Python 3.11 trở lên sau khi đặt GGUF F16 và giải nén llama.cpp b12977 Vulkan như ở trên.

```powershell
$env:PYTHONUTF8 = '1'
$env:GGML_VK_VISIBLE_DEVICES = '0'
$env:LLAMA_BIN_DIR = (Resolve-Path 'models/llama-b12977-vulkan').Path
$base = 'models/Qwen3-0.6B-F16.gguf'
$q4 = 'models/Qwen3-0.6B-Q4_K_M.gguf'
$q8 = 'models/Qwen3-0.6B-Q8_0.gguf'
& "$env:LLAMA_BIN_DIR/llama-quantize.exe" $base $q8 Q8_0
& "$env:LLAMA_BIN_DIR/llama-quantize.exe" $base $q4 Q4_K_M
python steps/1_kv.py --model $q4 --config data/configs/Qwen3-0.6B.json --cache-types f16 q8_0
python steps/2_prompt_order.py --model $q4 --turns 20 --trim-demo
python steps/3_quant.py --models $q4 $q8 $base --base-model $base --ctx 512 --chunks 8 --repeats 5
$ladder = Get-Content -Raw -Encoding UTF8 results/quant.json | ConvertFrom-Json
$selected = $ladder.rows | Where-Object { $_.gate.pass } | Sort-Object tg128_tok_s -Descending | Select-Object -First 1
python steps/4_sweep.py --model "models/$($selected.model)" --np 1 2 4 --n 20 --n-predict 32 --slo-ttft 2 --slo-itl 0.1 --seed 22
python verify.py
```
