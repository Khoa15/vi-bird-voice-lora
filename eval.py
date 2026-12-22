"""Before vs after on the same sentences: base model cloning from ref.wav vs the LoRA model.

Score = cosine similarity between speaker embeddings (VieNeu's own speaker encoder)
of each generated clip and the held-out ref.wav. Higher = closer to the target voice.

    python eval.py --ref finetune/dataset/ref.wav --model finetune/output/RUN/merged --voice RUN --out ../results
"""
import argparse, pathlib
import numpy as np, soundfile as sf
from vieneu import Vieneu

TEXTS = ["Tại sao bầu trời lại có màu xanh?",
         "Con mèo nhỏ ngủ trưa dưới gốc cây bên bờ ao.",
         "Một cộng một bằng hai, hai cộng hai bằng bốn."]

ap = argparse.ArgumentParser()
ap.add_argument("--ref", required=True); ap.add_argument("--model", required=True)
ap.add_argument("--voice", required=True); ap.add_argument("--out", default="results")
a = ap.parse_args()
out = pathlib.Path(a.out); out.mkdir(parents=True, exist_ok=True)

spk = Vieneu(mode="v3turbo", backend="onnx").engine._ensure_speaker_encoder()
def emb(wav, sr):
    e = np.asarray(spk.embed(np.asarray(wav, dtype=np.float32), sr)).ravel()
    return e / np.linalg.norm(e)
ref, sr = sf.read(a.ref, dtype="float32", always_2d=True)
target = emb(ref.mean(1), sr)

models = {"base_clone": (Vieneu(mode="v3turbo"), {"ref_audio": a.ref}),
          "lora": (Vieneu(mode="v3turbo", backbone_repo=a.model), {"voice": a.voice})}
lines = ["| sentence | base_clone | lora |", "|---|---|---|"]
for i, text in enumerate(TEXTS):
    sims = []
    for name, (tts, kw) in models.items():
        wav = tts.infer(text, **kw)
        tts.save(wav, str(out / f"{name}_{i}.wav"))
        sims.append(float(emb(wav, tts.sample_rate) @ target))
    lines.append(f"| {text} | {sims[0]:.3f} | {sims[1]:.3f} |")
(out / "speaker_similarity.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
print("\n".join(lines))
