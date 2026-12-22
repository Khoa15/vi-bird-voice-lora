# vi-bird-voice-lora

LoRA fine-tune **VieNeu-TTS v3 Turbo** để model **đọc văn bản tiếng Việt bằng giọng giống tiếng chim**.
[English](README.md)

## Kết quả (lần chạy thật đầu tiên: Colab T4, 22/12/2026, `bash run.sh` mặc định)

300 clip, 95 bước LoRA, train khoảng 2,5 phút.

| Eval (9 dòng giữ riêng) | bước 0 | bước 20 | bước 40 | bước 60 | bước 80 | cuối |
|---|---|---|---|---|---|---|
| loss | 6.016 | 5.423 | 5.174 | 5.088 | 5.060 | 5.058 |
| acc_cb0 | 0.057 | 0.077 | 0.167 | 0.165 | 0.171 | 0.169 |

| Độ giống giọng so với ref.wav | model gốc, clone một lần | LoRA |
|---|---|---|
| Tại sao bầu trời lại có màu xanh? | 0.415 | **0.454** |
| Con mèo nhỏ ngủ trưa dưới gốc cây bên bờ ao. | **0.392** | 0.324 |
| Một cộng một bằng hai, hai cộng hai bằng bốn. | **0.430** | 0.319 |

Đọc kết quả cho thật:
- LoRA có học: eval loss giảm 16%, độ chính xác codebook 0 tăng gấp ba. Cả hai gần như đứng từ bước 60, trong khi learning rate giảm về 0 ở bước 95.
- Vẫn còn yếu. Upstream nói `acc_cb0` thường 0.2–0.4 *trước khi* train trên giọng của họ; ở đây cuối cùng chỉ 0.17. Nguyên nhân có thể (chưa kiểm chứng): giọng nâng 9 nửa cung khác xa mọi giọng model gốc từng nghe, nên mã audio khó đoán.
- LoRA thắng clone một lần ở 1/3 câu. Độ giống dùng speaker encoder của VieNeu, vốn train trên giọng người nên có thể không đo tốt độ "giống chim", và mỗi số chỉ là một clip sinh ngẫu nhiên. Ba clip là quá ít để kết luận: nghe `results/*.wav`.
- Dòng `voice 'vi_bird' (no reference codes — embedding only)` là đúng thiết kế: giọng LoRA của upstream chỉ dựa vào speaker embedding.

Cũng đã chạy ở môi trường viết code: `birdify.py` trên một clip tiếng Việt thật của repo upstream nâng cao độ trung vị từ 233 Hz lên 408 Hz (pYIN).

## Lựa chọn

| Phần | Chọn | Lý do |
|---|---|---|
| Model gốc | [pnnbao-ump/VieNeu-TTS-v3-Turbo](https://huggingface.co/pnnbao-ump/VieNeu-TTS-v3-Turbo) (Apache-2.0) | TTS tiếng Việt, nhỏ (~250 MB), backbone kiểu LLM Qwen, có công thức LoRA chính thức trong [pnnbao97/VieNeu-TTS](https://github.com/pnnbao97/VieNeu-TTS/tree/main/finetune) |
| Dữ liệu | 300 clip của [InfoRe 25h](https://huggingface.co/datasets/doof-ferb/infore1_25hours) (CC-BY-4.0, một người đọc nữ) | Giọng người Việt thật, có lời đọc, một người nói (một LoRA học một giọng); 300 clip ≈ 10–30 phút như công thức gốc khuyên |
| Giọng chim | `birdify.py`: nâng cao độ mọi clip thật lên 9 nửa cung (librosa) | LoRA cho TTS cần audio có lời khớp với chữ. Tiếng chim không có chữ tiếng Việt nên không dùng làm dữ liệu train được. Âm sắc giống chim đến từ **biến đổi ghi âm giọng người thật**, không phải từ ghi âm chim |
| LoRA | rank 16, alpha 32, attention + MLP của backbone, lr 2e-4, 5 epoch | Mặc định của upstream; 5 epoch vì dữ liệu ít |
| Đánh giá | `eval.py`: model gốc clone từ một clip giữ riêng so với model LoRA, cùng 3 câu | Điểm = cosine giữa speaker embedding (bộ mã hoá của chính VieNeu) và clip giọng chim giữ riêng. Thêm eval loss / `acc_cb0` trước và sau train |

Code upstream được ghim ở commit `a7dc51b`.

## File

```
get_data.py   300 clip InfoRe + 1 ref.wav giữ riêng -> đúng bố cục dataset của VieNeu
birdify.py    nâng cao độ các clip (giữ nguyên chữ)
eval.py       trước/sau: file wav + results/speaker_similarity.md
run.sh        toàn bộ: data -> birdify -> prepare -> train LoRA -> merge -> eval
```

## Chạy (Google Colab, GPU T4 miễn phí)

Trên Mac:

```bash
git clone https://github.com/Khoa15/vi-bird-voice-lora && cd vi-bird-voice-lora && zip -r ../vi.zip .
```

Trong Colab: Runtime → Change runtime type → T4 GPU. Tải `vi.zip` lên ở khung Files, rồi:

```bash
!unzip -q vi.zip -d vi && cd vi && bash run.sh
```

Xong thì tải thư mục `vi/results/` về (`base_clone_*.wav`, `lora_*.wav`, `speaker_similarity.md`, `train.out`).
Tuỳ chọn: `N=900 bash run.sh` (nhiều clip và nhiều bước hơn; file parquet đầu có ~1000 clip), `STEPS=6` (giọng bớt cao).

## Xem gì

- `train.out`: eval loss và `acc_cb0` ở `[eval] step 0` so với cuối (upstream nói `acc_cb0` nên khởi đầu khoảng 0.2–0.4 rồi tăng).
- `speaker_similarity.md`: LoRA phải gần giọng chim hơn clone một lần.
- Nghe thử: còn nghe rõ từng chữ không?

## Giấy phép

Code: MIT. VieNeu-TTS: Apache-2.0. Dữ liệu InfoRe: CC-BY-4.0 (InfoRe Technology). Người đọc trong dataset là người thật; chỉ dùng model để demo, không dùng để giả giọng họ.
