"""Download N real clips of one Vietnamese speaker (InfoRe 25h, CC-BY-4.0) into VieNeu's dataset layout.

    python get_data.py --n 300 --out VieNeu-TTS/finetune/dataset

Writes <out>/metadata.csv (file_name|text), <out>/raw_audio/*.wav,
and a held-out clip <out>/ref.wav (+ ref.txt) that is never used for training.
"""
import argparse, pathlib
from datasets import load_dataset, Audio

ap = argparse.ArgumentParser()
ap.add_argument("--n", type=int, default=300)
ap.add_argument("--out", default="VieNeu-TTS/finetune/dataset")
a = ap.parse_args()

out = pathlib.Path(a.out); (out / "raw_audio").mkdir(parents=True, exist_ok=True)
ds = load_dataset("doof-ferb/infore1_25hours", split="train", streaming=True)
ds = ds.cast_column("audio", Audio(decode=False))  # raw wav bytes, no decoder needed

with open(out / "metadata.csv", "w", encoding="utf-8") as f:
    for i, row in enumerate(ds.take(a.n + 1)):
        if i == a.n:  # last clip = held-out reference for eval
            (out / "ref.wav").write_bytes(row["audio"]["bytes"])
            (out / "ref.txt").write_text(row["transcription"], encoding="utf-8")
            break
        name = f"{i:04d}.wav"  # InfoRe clips are wav
        (out / "raw_audio" / name).write_bytes(row["audio"]["bytes"])
        f.write(f"{name}|{row['transcription']}\n")
print(f"{a.n} clips + ref.wav -> {out}")
