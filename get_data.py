"""Download N real clips of one Vietnamese speaker (InfoRe 25h, CC-BY-4.0) into VieNeu's dataset layout.

    python get_data.py --n 300 --out VieNeu-TTS/finetune/dataset

Reads the first parquet shard (~1000 clips) directly: no streaming, so no background
threads left alive at exit. Writes <out>/metadata.csv (file_name|text), <out>/raw_audio/*.wav,
and a held-out clip <out>/ref.wav (+ ref.txt) that is never used for training.
"""
import argparse, pathlib
import pyarrow.parquet as pq
from huggingface_hub import hf_hub_download

ap = argparse.ArgumentParser()
ap.add_argument("--n", type=int, default=300)
ap.add_argument("--out", default="VieNeu-TTS/finetune/dataset")
a = ap.parse_args()

shard = hf_hub_download("doof-ferb/infore1_25hours", "data/train-00000-of-00015.parquet", repo_type="dataset")
rows = pq.read_table(shard).slice(0, a.n + 1).to_pylist()  # audio = {"bytes": wav, "path": ...}

out = pathlib.Path(a.out); (out / "raw_audio").mkdir(parents=True, exist_ok=True)
*train, ref = rows
with open(out / "metadata.csv", "w", encoding="utf-8") as f:
    for i, r in enumerate(train):
        (out / "raw_audio" / f"{i:04d}.wav").write_bytes(r["audio"]["bytes"])
        f.write(f"{i:04d}.wav|{r['transcription']}\n")
(out / "ref.wav").write_bytes(ref["audio"]["bytes"])
(out / "ref.txt").write_text(ref["transcription"], encoding="utf-8")
print(f"{len(train)} clips + ref.wav -> {out}")
