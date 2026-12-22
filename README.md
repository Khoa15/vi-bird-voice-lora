# vi-bird-voice-lora

LoRA fine-tune of **VieNeu-TTS v3 Turbo** so it reads **Vietnamese text in a bird-like voice**.
[Tiếng Việt](README.vi.md)

## Status

**Not run yet.** No numbers or audio in this repo come from a run. `results/` is filled by `run.sh`.
The environment where this was written cannot reach huggingface.co and has no GPU, and the upstream
trainer needs CUDA, so the run happens on a free Colab T4 (steps below).

The one thing that did run here: `birdify.py` on one real Vietnamese clip (`examples/audio_ref/example.wav` from the upstream repo): median pitch went from 233 Hz to 408 Hz (pYIN), in 4 s on CPU.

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
Options: `N=500 STEPS=7 bash run.sh` (more clips, less extreme pitch).

## What to look at

- `train.out`: `[eval] step 0` vs final eval loss and `acc_cb0` (upstream says `acc_cb0` should start around 0.2–0.4 and rise).
- `speaker_similarity.md`: LoRA should be closer to the bird voice than one-shot cloning.
- Listen: can you still understand every word?

## Licences

Code: MIT. VieNeu-TTS: Apache-2.0. InfoRe data: CC-BY-4.0 (InfoRe Technology). The dataset reader is a real
person; use the model for demos, not to imitate them.
