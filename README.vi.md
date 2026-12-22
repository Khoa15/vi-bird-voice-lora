# vi-bird-voice-lora

LoRA fine-tune **VieNeu-TTS v3 Turbo** để model **đọc văn bản tiếng Việt bằng giọng giống tiếng chim**.
[English](README.md)

## Trạng thái

**Chưa chạy.** Không có số liệu hay audio nào trong repo này là từ một lần chạy. `results/` do `run.sh` tạo ra.
Môi trường viết code không vào được huggingface.co và không có GPU, còn script train gốc cần CUDA, nên chạy trên Colab T4 miễn phí (các bước bên dưới).

Phần duy nhất đã chạy thật ở đây: `birdify.py` trên một clip tiếng Việt thật (`examples/audio_ref/example.wav` của repo upstream): cao độ trung vị từ 233 Hz lên 408 Hz (đo bằng pYIN), mất 4 giây trên CPU.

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
Tuỳ chọn: `N=500 STEPS=7 bash run.sh` (nhiều clip hơn, giọng bớt cao).

## Xem gì

- `train.out`: eval loss và `acc_cb0` ở `[eval] step 0` so với cuối (upstream nói `acc_cb0` nên khởi đầu khoảng 0.2–0.4 rồi tăng).
- `speaker_similarity.md`: LoRA phải gần giọng chim hơn clone một lần.
- Nghe thử: còn nghe rõ từng chữ không?

## Giấy phép

Code: MIT. VieNeu-TTS: Apache-2.0. Dữ liệu InfoRe: CC-BY-4.0 (InfoRe Technology). Người đọc trong dataset là người thật; chỉ dùng model để demo, không dùng để giả giọng họ.
