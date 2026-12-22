# vi-bird-voice-lora

LoRA fine-tune of **VieNeu-TTS v3 Turbo** so it reads **Vietnamese text in a bird-like voice**.
[Tiếng Việt](README.vi.md)

## Results (first real run: Colab T4, Dec 22 2026, `bash run.sh` defaults)

300 clips, 95 LoRA steps, about 2.5 min of training.

| Eval (9 held-out rows) | step 0 | step 20 | step 40 | step 60 | step 80 | final |
|---|---|---|---|---|---|---|
| loss | 6.016 | 5.423 | 5.174 | 5.088 | 5.060 | 5.058 |
| acc_cb0 | 0.057 | 0.077 | 0.167 | 0.165 | 0.171 | 0.169 |

| Speaker similarity to ref.wav | base model, one-shot clone | LoRA |
|---|---|---|
| Tại sao bầu trời lại có màu xanh? | 0.415 | **0.454** |
| Con mèo nhỏ ngủ trưa dưới gốc cây bên bờ ao. | **0.392** | 0.324 |
| Một cộng một bằng hai, hai cộng hai bằng bốn. | **0.430** | 0.319 |

What this says, honestly:
- The LoRA learned something: eval loss fell 16% and codebook-0 accuracy tripled. Both had nearly flattened by step 60, while the learning rate decayed to zero at step 95.
- It is still weak. Upstream says `acc_cb0` is usually 0.2–0.4 *before* training on its own voices; here it ends at 0.17. Likely cause (not verified): a +9 semitone voice is far from anything the base model has heard, so its audio codes are hard to predict.
- The LoRA beat one-shot cloning on 1 of 3 sentences. Similarity uses VieNeu's speaker encoder, which was trained on human voices and may not measure "bird-like" well, and each number is one sampled clip. Three clips is too few to call a winner: listen to `results/*.wav`.
- `voice 'vi_bird' (no reference codes — embedding only)` is expected: upstream LoRA voices are conditioned on the speaker embedding only, by design.

Also ran in the build environment: `birdify.py` on one real Vietnamese clip from the upstream repo raised median pitch from 233 Hz to 408 Hz (pYIN).

## Choices

| Part | Choice | Why |
|---|---|---|
| Base model | [pnnbao-ump/VieNeu-TTS-v3-Turbo](https://huggingface.co/pnnbao-ump/VieNeu-TTS-v3-Turbo) (Apache-2.0) | Vietnamese TTS, small (~250 MB weights), Qwen-style LLM backbone, official LoRA recipe in [pnnbao97/VieNeu-TTS](https://github.com/pnnbao97/VieNeu-TTS/tree/main/finetune) |
| Data | 300 clips of [InfoRe 25h](https://huggingface.co/datasets/doof-ferb/infore1_25hours) (CC-BY-4.0, one female reader) | Real Vietnamese speech with transcripts, one speaker (a LoRA learns one voice); 300 clips ≈ the 10–30 min the recipe asks for |
| Bird voice | `birdify.py`: pitch-shift every real clip up 9 semitones (librosa) | A TTS LoRA needs audio whose words match the text. Bird calls have no Vietnamese words, so they cannot be training data. The bird-like timbre comes from **transforming real human recordings**, not from bird audio |
| LoRA | rank 16, alpha 32, backbone attention + MLP, lr 2e-4, 5 epochs | Upstream defaults; 5 epochs because the set is small |
| Eval | `eval.py`: base model cloning from a held-out clip vs the LoRA model, same 3 sentences | Score = cosine similarity of speaker embeddings (VieNeu's own encoder) to the held-out bird-voice clip. Plus eval loss / `acc_cb0` before and after training |

Upstream code is pinned to commit `a7dc51b`.

## Files

```
get_data.py   300 InfoRe clips + 1 held-out ref.wav -> VieNeu dataset layout
birdify.py    pitch-shift clips up (text unchanged)
eval.py       before/after: wavs + results/speaker_similarity.md
run.sh        whole pipeline: data -> birdify -> prepare -> LoRA train -> merge -> eval
```

## Run (Google Colab, free T4 GPU)

On your Mac:

```bash
git clone https://github.com/Khoa15/vi-bird-voice-lora && cd vi-bird-voice-lora && zip -r ../vi.zip .
```

In Colab: Runtime → Change runtime type → T4 GPU. Upload `vi.zip` in the Files panel, then:

```bash
!unzip -q vi.zip -d vi && cd vi && bash run.sh
```

Then download `vi/results/` (`base_clone_*.wav`, `lora_*.wav`, `speaker_similarity.md`, `train.out`).
Options: `N=900 bash run.sh` (more clips and steps; the first parquet shard has ~1000), `STEPS=6` (less extreme pitch).

## What to look at

- `train.out`: `[eval] step 0` vs final eval loss and `acc_cb0` (upstream says `acc_cb0` should start around 0.2–0.4 and rise).
- `speaker_similarity.md`: LoRA should be closer to the bird voice than one-shot cloning.
- Listen: can you still understand every word?

## Licences

Code: MIT. VieNeu-TTS: Apache-2.0. InfoRe data: CC-BY-4.0 (InfoRe Technology). The dataset reader is a real
person; use the model for demos, not to imitate them.
