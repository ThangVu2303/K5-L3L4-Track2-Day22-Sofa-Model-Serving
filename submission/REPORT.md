# LAB 22 · Báo cáo: engine + quant nào cho Trợ lý Vận hành trên máy của chúng tôi?

Nhóm: Sofa · Máy: Intel Core i5-11400H, RAM 16 GB, NVIDIA RTX 3050 Laptop 4 GB VRAM (driver 462.75), Windows 11 · Engine + phiên bản: llama.cpp b12977 (commit 1579b0254), bản **Vulkan** cho Windows x64
Model: Qwen3-1.7B (Q4_K_M, Q8_0; base KLD từ BF16) · Ngày đo: 08/12/2026

> Vì sao 1.7B thay vì 8B của đề: GPU chỉ có 4 GB VRAM nên Qwen3-8B Q4_K_M (5,0 GB) không nằm trọn trên GPU, phải chia lớp sang CPU; Q8_0 (8,7 GB) còn sát giới hạn RAM. Qwen3-1.7B cả hai bản quant nằm trọn trên GPU (`offloaded 29/29 layers to GPU`).
> Vì sao Vulkan thay vì CUDA: driver 462.75 chỉ hỗ trợ tới CUDA 11.2, còn bản CUDA thấp nhất của b12977 là 12.4. Mọi số trong báo cáo đo bằng cùng một bản Vulkan, `GGML_VK_VISIBLE_DEVICES=0` (chỉ RTX 3050, không dùng Intel UHD).

## Khuyến nghị

Trên máy này (RTX 3050 4 GB, llama.cpp b12977 Vulkan), **không bản quant nào của Qwen3-1.7B qua gate đã đặt trước**. Cả hai trượt cửa 1 vì same-top < 90 %, nên chúng tôi **không khuyến nghị ship** cấu hình nào lên Trợ lý Vận hành thật. Nếu cần một cấu hình cho thử nghiệm nội bộ, chọn **Qwen3-1.7B-Q8_0 với `-np 1`**. Bản này **trượt gate** (same-top 89,0 %, chỉ thiếu 1 điểm; KLD 0,0053 và tiếng Việt 21/30 đều trong ngưỡng). Knee của nó là **1,168 req/s** dưới SLO TTFT p95 ≤ 2 s (p95 1,49 s, goodput 1,10 req/s, ITL p50 16 ms), và knee này không thấp hơn `-np 4` dù ITL thấp nhất.
Đường để ship: cùng file Q8_0 chạy trên backend CPU thì qua cửa 1 (same-top 97,2 %, KLD 0,0015; xem mục 3). Vì vậy bước tiếp theo là cập nhật driver NVIDIA để dùng bản CUDA, hoặc đo lại tốc độ và knee trên CPU, rồi chạy lại gate trên đúng engine đó.

| | Giá trị | Lấy từ |
|---|---|---|
| Bản quant khuyến nghị | Qwen3-1.7B-Q8_0 (**trượt gate** cửa 1: same-top 89,0 % < 90 %; chỉ để thử nghiệm nội bộ, không ship) | `results/quant.json` |
| Số slot (-np) | 1 | `results/sweep.json` |
| Knee dưới SLO (req/s) | 1,168 (p95 TTFT 1,49 s, goodput 1,10 req/s) | `results/sweep.json` |
| SLO đã ghi trước khi đo | TTFT p95 ≤ 2 s · ITL ≤ 100 ms (ghi 08/12/2026 trước khi chạy `steps/4_sweep.py`; mặc định của đề: tài xế chờ được ~2 s cho chữ đầu, 100 ms/token vẫn đọc trôi) | |

## 1 · KV calculator

Công thức cho attention chuẩn (Qwen3 là full attention, GQA):
**bytes/token = 2 (K và V) × layers × kv_heads × head_dim × bytes/phần tử**, với f16 = 2 byte, q8_0 = 34/32 byte (khối 32 int8 + 1 scale fp16).
Hàm (`servekit/kv.py`) từ chối model MLA (`kv_lora_rank`), hybrid (`layer_types` không toàn `full_attention`) và sliding-window, thay vì trả số sai.

| Config | layers | kv_heads | head_dim | bytes/token (f16) | MiB @ 4096 | MiB @ 32k |
|---|---|---|---|---|---|---|
| Qwen3-1.7B | 28 | 8 | 128 | 114688 (112 KiB) | 448 | 3584 |
| Qwen3-4B | 36 | 8 | 128 | 147456 (144 KiB) | 576 | 4608 |
| Qwen3-8B | 36 | 8 | 128 | 147456 (144 KiB) | 576 | 4608 |
| Qwen3-14B | 40 | 8 | 128 | 163840 (160 KiB) | 640 | 5120 |

KV/token chỉ phụ thuộc layers × kv_heads × head_dim, không phụ thuộc số tham số: 0.6B và 1.7B cùng 112 KiB/token, 4B và 8B cùng 144 KiB/token, vì cùng số layer và cùng 8 KV head (GQA).

Đối chiếu với llama-server (Qwen3-1.7B-Q4_K_M, `-c 4096 -np 1 -v`), lấy dòng `llama_kv_cache: size = …` lần in thứ hai (lần đầu 0,00 MiB là lượt thử "fit"):

| KV cache | Tính | Server báo | Lệch |
|---|---|---|---|
| f16 | 448,00 MiB | 448,00 MiB (K 224 + V 224, 4096 cells, 28 layers) | 0,00 % |
| q8_0 (`-ctk q8_0 -ctv q8_0 -fa on`) | 238,00 MiB | 238,00 MiB (K 119 + V 119) | 0,00 % |

Lệch 0 % vì llama.cpp cấp đúng `n_ctx` cell cho mỗi layer, không làm tròn hay đệm thêm ở `-c 4096`; buffer nằm trên `Vulkan0` (RTX 3050). Log: `results/logs/kv-Qwen3-1.7B-Q4_K_M-{f16,q8_0}.log`.

Hệ quả cho sweep (task 4), vì starter đặt `-c = 4096 × -np`: KV f16 là 448 MiB với `-np 1`, 1792 MiB với `-np 4`, và 3584 MiB với `-np 8`. Cộng 1,1 GB weights của Q4_K_M thì `-np 8` vượt 4 GB VRAM, nên driver có thể tràn sang RAM dùng chung. KV q8_0 gần như giảm một nửa (1904 MiB với `-np 8`).

## 2 · Thứ tự prompt

**Dự đoán (viết lúc 08/12/2026, trước khi chạy `steps/2_prompt_order.py`):**
- A (khối cố định ở đầu): từ lượt 2 trở đi, gần hết ~3.000 token lấy từ prefix cache (`cache_n` ≈ 2.950–3.000), chỉ phải tính lại vài chục token cuối (giờ + câu hỏi) → TTFT thấp và phẳng.
- B·reuse 0 (giờ ở đầu): giờ đổi mỗi lượt nên prefix chung chỉ là vài token trước giờ → `cache_n` gần 0, `prompt_n` ≈ toàn bộ prompt → TTFT ≈ một lượt prefill lạnh ở mọi lượt, cao hơn A nhiều lần.
- B·reuse 256: chúng tôi đoán **không cứu được** B (TTFT ≈ B·reuse 0). Dự đoán này không độc lập: README đã nói trước kết quả đó. Lý do theo README: vòng reuse chỉ bỏ qua token thừa trong cache, không bỏ qua token mới của prompt.
- Trên RTX 3050, prefill của 1.7B nhanh hơn nhiều so với 8B trên M4, nên TTFT tuyệt đối có thể chỉ vài trăm ms. Ta đoán chênh lệch A/B vẫn rõ theo tỉ lệ.

**Kết quả** (Qwen3-1.7B-Q4_K_M, `-np 1 -c 8192`, 20 lượt mỗi biến thể, `n_predict 8`; `results/prompt_order.json`):

| Biến thể | TTFT trung vị | TTFT trung bình | TTFT các lượt (min–max) | `prompt_n` trung vị | `cache_n` trung vị |
|---|---|---|---|---|---|
| A·reuse 0 | **127 ms** | 138 ms | 122–293 ms | 42,5 | 2990 |
| B·reuse 0 | **4931 ms** | 4925 ms | 4543–5338 ms | 3018,5 | 14 |
| B·reuse 256 | **5052 ms** | 5103 ms | 4931–5400 ms | 3018,5 | 14 |

- A đúng như dự đoán. Server chỉ tính lại khoảng 42 token (giờ và câu hỏi), còn 2990 token lấy từ cache. TTFT khoảng 0,13 s.
- B tính lại toàn bộ khoảng 3.018 token ở **mọi** lượt, kể cả lượt sau. `cache_n` = 14 là phần prefix trước giờ, giống nhau giữa các lượt. B chậm hơn A khoảng **39 lần** (4931 / 127 ms), dù số token gần như bằng nhau.
- `--cache-reuse 256` không cứu được B: `cache_n` vẫn 14, TTFT 5052 ms, trong khoảng nhiễu của B·reuse 0. Kết quả khớp dự đoán, nhưng dự đoán này lấy từ README, không phải tự suy ra. Cơ chế: token giờ đổi nằm ở đầu là *token mới* của prompt. Vòng reuse chỉ bỏ qua token *thừa trong cache* để tìm đoạn khớp ≥ 256 token, không nhảy qua token mới, nên mọi khối phía sau giờ đều không được dùng lại.
- Thí nghiệm `--trim-demo` cho thấy reuse có tác dụng ở đâu. Prompt mới là prompt cũ bỏ đi một ghi chú ở đầu (như khi cắt lịch sử). Với reuse 0, server tính lại 3000 token, TTFT 4311 ms. Với reuse 256, server lấy lại 3002 token từ cache bằng cách dịch KV, chỉ tính 1 token, TTFT **162 ms**.
- Suy ra prefill lạnh trên máy này khoảng 3018 token / 4,9 s ≈ 610 token/s. Bài học: đặt mọi thứ thay đổi (giờ, câu hỏi) ở **cuối** prompt. `--cache-reuse` không sửa được bố cục sai.

![TTFT theo lượt](../results/prompt_order.svg)

## 3 · Quant ladder và gate

Ngưỡng (đã ghi trong `submission/gate.json` trước khi đo: file sửa lần cuối 21:44:47, số đo bắt đầu 21:46:22): **mean KLD ≤ 0,05**, **same-top ≥ 90 %**, **tụt điểm tiếng Việt ≤ 6,7 điểm** so với bản lớn nhất. Lý do: Trợ lý Vận hành gọi tool và trả số liệu, nên chỉ chấp nhận bản quant gần như không đổi token đầu. Bộ tiếng Việt chỉ có 30 câu (1 câu = 3,3 điểm), nên cho phép tụt tối đa 2 câu để không trượt vì nhiễu một câu.

Base logits: tự tính từ Qwen3-1.7B **BF16** (`unsloth/Qwen3-1.7B-GGUF`, sha256 `3412cc86…`) trên `data/logix/kld_text.txt`, `-c 512`, 8 chunk. Tốc độ đo bằng `llama-bench` pp512/tg128, 5 lần lặp, trên RTX 3050 (Vulkan).

| Bản | Kích thước | tg128 (t/s) | pp512 (t/s) | Mean KLD | Same-top | PPL(Q)/PPL(base) | Tiếng Việt | Cửa 1 | Cửa 3 | Gate |
|---|---|---|---|---|---|---|---|---|---|---|
| Qwen3-1.7B-Q4_K_M | 1,03 GiB | **82,1 ± 2,8** | 746 ± 9 | 0,0215 | 85,6 % | 1,020 | 20/30 (66,7 %) | trượt (same-top) | qua (−3,3 điểm) | **TRƯỢT** |
| Qwen3-1.7B-Q8_0 | 1,71 GiB | **67,7 ± 4,7** | 684 ± 17 | 0,0053 | 89,0 % | 1,008 | 21/30 (70,0 %) | trượt (same-top) | qua (bản tham chiếu) | **TRƯỢT** |

Cả hai bản đều qua ngưỡng KLD và cửa 3, nhưng **trượt same-top ≥ 90 %**: Q8_0 thiếu 1 điểm, Q4_K_M thiếu 4,4 điểm. Chúng tôi không nới ngưỡng sau khi thấy số.

**Chẩn đoán vì sao Q8_0 chỉ trùng 89 %** (đo thêm sau khi có kết quả gate, không thay kết quả chính thức; số, sai số và lệnh ở `results/kld_backend_diag.json`). Số mẫu của GV cho Q8_0 (0.6B, Metal) là 98 % same-top. Chúng tôi tính lại base bằng bản **CPU** của cùng build b12977 rồi so:

| So với base tính bằng CPU | Mean KLD | Same-top |
|---|---|---|
| BF16 chạy trên Vulkan | 0,00018 | 99,6 % |
| Q8_0 chạy trên CPU | 0,0015 | **97,2 %** |
| Q8_0 chạy trên Vulkan | 0,0049 | **88,9 %** |
| Q4_K_M chạy trên CPU | 0,0213 | 89,5 % |
| Q4_K_M chạy trên Vulkan | 0,0220 | 85,7 % |

Base logits đúng: BF16 trên Vulkan gần như trùng CPU. Phần lệch thêm nằm ở **đường tính ma trận lượng tử hoá của backend Vulkan** trên máy này. Cùng file Q8_0, chạy trên CPU thì qua cửa 1 (97,2 %), chạy trên Vulkan thì trượt (88,9 %). Q4_K_M trượt trên cả hai backend. Kết luận: *engine là một phần của chất lượng*. Gate phải đo đúng engine sẽ phục vụ, và với Vulkan trên máy này thì không bản quant nào qua.

**Quant tăng tốc pha nào?** Decode (tg128) nhanh hơn rõ: Q4_K_M 82,1 so với Q8_0 67,7 t/s, tức **+21 %**. Decode bị giới hạn bởi băng thông bộ nhớ, và file nhỏ hơn 40 % nên phải đọc ít byte hơn mỗi token. Prefill (pp512) chỉ chênh 746 so với 684 t/s (+9 %), vì prefill bị giới hạn bởi tính toán. Đúng như đề nói, quant chủ yếu tăng tốc decode. Trên máy này prefill vẫn hưởng một chút, có thể vì kernel Q4_K của Vulkan hiệu quả hơn Q8_0. Ở cửa 3, Q4_K_M sai 10 câu, Q8_0 sai 9. Có 8 câu cả hai cùng sai: cộng khối lượng, luật COD, quá tải, y tế. Q4_K_M sai riêng vi17 và vi28, Q8_0 sai riêng vi27. Chênh 1 câu nằm trong mức nhiễu của bộ 30 câu.

![Quant ladder](../results/quant.svg)

## 4 · Knee

Cấu hình đo: Qwen3-1.7B-Q8_0, tải **open-loop Poisson** (request không chờ nhau), 20 request mỗi mức, cùng seed 22 cho mọi mức và mọi `-np`, prefix 3k token dùng chung, `n_predict 32` + `ignore_eos`, `-c = 4096 × -np`. Mỗi slot được warm-up trước. Rate tự chọn theo một request chạy một mình ở `-np 1` (e2e 0,64 s → khoảng 1,56 req/s mỗi slot). Knee = rate cao nhất còn p95 TTFT ≤ 2 s và hàng chờ không dài ra, dừng ở mức trượt đầu tiên.

| rate (req/s) | `-np 1` p95 TTFT / ITL p50 | `-np 2` p95 TTFT / ITL p50 | `-np 4` p95 TTFT / ITL p50 |
|---|---|---|---|
| 0,779 | 1,28 s / 15 ms | **2,06 s** / 23 ms | 1,04 s / 27 ms |
| 1,168 | 1,49 s / 16 ms | 1,25 s / 28 ms | 0,77 s / 36 ms |
| 1,558 | 2,48 s / 16 ms | 1,81 s / 33 ms | 2,20 s / 51 ms |
| 1,947 | 4,56 s ⚠ / 16 ms | 3,89 s ⚠ / 35 ms | 2,81 s / 54 ms |
| 2,336 | 5,91 s ⚠ / 16 ms | 3,96 s ⚠ / 30 ms | 2,91 s ⚠ / 43 ms |
| 3,115 | | | 4,75 s ⚠ / 54 ms |

⚠ = hàng chờ đang dài ra, không tính là knee.

| `-np` | Knee (req/s) | Goodput tại knee | Goodput lớn nhất | ITL p50 lúc tải nhẹ | Request một mình (TTFT / e2e) |
|---|---|---|---|---|---|
| 1 | **1,168** | 1,10 req/s | 1,10 req/s | 15 ms | 0,13 s / 0,64 s |
| 2 | không có (trượt ngay mức thấp nhất) | – | 1,30 req/s (ở 1,558) | 23 ms | 0,31 s / 1,10 s |
| 4 | **1,168** | 1,10 req/s | 1,19 req/s (ở 1,558) | 27 ms | 0,40 s / 1,02 s |

- **Thêm slot không đẩy knee lên.** `-np 1` và `-np 4` cùng knee 1,168 req/s. Tổng số request xong mỗi giây chỉ tăng nhẹ (1,28 lên 1,59 req/s ở tải quá), vì GPU đã bận với prefill và decode. Thêm slot chỉ chia nhỏ cùng một lượng tính toán.
- **Giá của việc thêm slot là ITL.** ITL p50 tăng từ 15 ms (`-np 1`) lên 23–35 ms (`-np 2`) và 27–54 ms (`-np 4`); p95 ITL ở `-np 4` lên tới 72 ms. Vẫn dưới SLO 100 ms, nhưng mỗi tài xế thấy chữ chạy chậm hơn 2–3 lần. TTFT của một request chạy một mình cũng tăng (0,13 s lên 0,40 s). `-np 4` chỉ thắng ở vùng *quá tải*: p95 tăng chậm hơn, ở 1,947 vẫn 2,81 s so với 4,56 s của `-np 1`.
- **`-np 2` không có knee là kết quả đọc theo quy tắc, không phải vì nó kém nhất.** Ở 0,779 req/s, hàng chờ ổn định và p50 chỉ 0,27 s. Nhưng 2 trong 20 request (dù dùng cache, `prompt_n` ≈ 42) chờ 2,06–2,33 s, đúng lúc vài request đến dồn, và với n = 20 thì p95 là request chậm thứ 19. Ở mức 1,168 và 1,558, p95 lại dưới SLO. Chúng tôi không tính các điểm "may mắn" sau một lần trượt. Với 20 request mỗi mức, knee có sai số ít nhất một bậc rate. Giữa 1,168 và 1,558 chưa đo, nên knee thật có thể nằm trong khoảng đó.
- Chọn `-np 1` vì cùng knee với `-np 4` nhưng ITL thấp nhất. KV chỉ 448 MiB, cộng 1,7 GB weights vẫn vừa 4 GB VRAM. `-np 4` cần 1792 MiB KV và sát giới hạn VRAM (mục 1). Chúng tôi không đo `-np 8`, vì KV f16 3584 MiB cộng weights vượt 4 GB VRAM.

![Knee](../results/sweep.svg)

## Giới hạn

- **Model nhỏ hơn đề:** Qwen3-1.7B thay cho Qwen3-8B (GPU 4 GB VRAM). Knee, tốc độ và mức nhạy với quant của 8B sẽ khác. Không suy số này sang 8B.
- **Engine quyết định chất lượng:** gate trượt chủ yếu vì backend Vulkan (Q8_0: 97,2 % same-top trên CPU, 88,9 % trên Vulkan). Kết luận "không bản nào qua" chỉ đúng cho llama.cpp b12977 Vulkan với driver NVIDIA 462.75 trên máy này. Bản CUDA, hoặc driver/build khác, có thể cho kết quả khác. Phép chẩn đoán CPU đo sau khi đã có kết quả gate, và chỉ có số cửa 1, chưa có cửa 3 và tốc độ trên CPU.
- **Laptop, không phải server:** chạy cắm sạc, nhưng không khoá xung GPU. Có thể bị throttle nhiệt: tg128 của Q8_0 dao động 62–72 t/s giữa các lần lặp (± 4,7). Chúng tôi không đảm bảo mọi app nền và OneDrive đã tắt trong lúc đo. Vulkan báo 8 GB "VRAM" vì cộng cả RAM dùng chung: ở `-np 4` có thể một phần buffer đã nằm ngoài VRAM thật mà không báo lỗi.
- **Mẫu nhỏ:** KLD trên 8 chunk × 512 token (sai số same-top ± 0,7 điểm, nên Q8_0 89,0 % cách ngưỡng 90 % chưa tới 2 sai số). Tiếng Việt chỉ 30 câu (1 câu = 3,3 điểm). Sweep 20 request mỗi mức, p95 là request chậm thứ 19, nên `-np 2` mất knee vì 2 request. Mỗi biến thể prompt 20 lượt, sweep và gate chạy một lần, không lặp lại cả thí nghiệm.
- **Tải tổng hợp:** mọi request dùng chung prefix 3k token, đã warm-up, output cố định 32 token. Tải thật có prefix khác nhau và câu trả lời dài hơn sẽ có knee thấp hơn. Chúng tôi chưa đo `--prefix unique`, cửa 2 (context dài) và `-np 8`.
- **Ngưỡng gate và dự đoán:** dự đoán task 2 về `--cache-reuse` không độc lập vì README đã nêu kết quả. Ngưỡng same-top 90 % là lựa chọn của nhóm. Với ngưỡng mẫu 85 % của GV thì Q8_0 sẽ qua, nhưng chúng tôi giữ ngưỡng đã ghi trước khi đo.
- **Starter đã sửa cho Windows** (`servekit/server.py`): tìm `llama-server.exe` trong `LLAMA_BIN_DIR`, tắt server bằng `terminate()` thay cho SIGINT. Không đổi cách đo. 41 test vẫn pass.

## Cách chạy lại

Môi trường: Windows 11, Python 3.11.9 (chỉ stdlib), llama.cpp **b12977** bản `llama-b12977-bin-win-vulkan-x64.zip` (commit 1579b0254) từ github.com/ggml-org/llama.cpp/releases. Model tải bằng `python tools/get_models.py --tier 8gb` (đã kiểm sha256). Bản BF16 làm base KLD tải tay từ `unsloth/Qwen3-1.7B-GGUF` (sha256 `3412cc86f04dd7b49cb5fe05249690a95d643ee0f1f980cd5e777a8f40eb37f9`). Lệnh đầy đủ của từng lần chạy server có trong trường `argv` của `results/*.json`.

```powershell
$env:LLAMA_BIN_DIR = "F:\llama.cpp\vulkan"      # thư mục có llama-server.exe, llama-bench.exe, llama-perplexity.exe
$env:N22_MODELS    = "F:\lab22-models"
$env:GGML_VK_VISIBLE_DEVICES = "0"              # chỉ RTX 3050; không có biến này Vulkan thấy cả Intel UHD
$env:PYTHONUTF8    = "1"                        # console Windows cp1252: thiếu biến này script lỗi khi in "→"

python steps/1_kv.py --model F:\lab22-models\Qwen3-1.7B-Q4_K_M.gguf --config data/configs/Qwen3-1.7B.json --cache-types f16 q8_0
python steps/2_prompt_order.py --model F:\lab22-models\Qwen3-1.7B-Q4_K_M.gguf --trim-demo
# submission/gate.json phải có ngưỡng trước bước này
python steps/3_quant.py --models F:\lab22-models\Qwen3-1.7B-Q4_K_M.gguf F:\lab22-models\Qwen3-1.7B-Q8_0.gguf --base-model F:\lab22-models\Qwen3-1.7B-BF16.gguf
python steps/4_sweep.py --model F:\lab22-models\Qwen3-1.7B-Q8_0.gguf --np 1 2 4 --slo-ttft 2 --slo-itl 0.1
python verify.py
```

Các tham số đều để mặc định của starter, trừ những gì ghi ở trên: task 2 dùng 20 lượt, `n_predict 8`. Task 3 dùng `-c 512`, 8 chunk, `llama-bench` 5 lần lặp. Task 4 dùng 20 request mỗi mức, seed 22, `n_predict 32`, prefix chung. Starter chạy trên Windows cần bản `servekit/server.py` đã sửa trong repo này. Phép chẩn đoán CPU/Vulkan chạy `llama-perplexity` trực tiếp bằng bản CPU và bản Vulkan của cùng build; lệnh ghi trong `results/kld_backend_diag.json`.
