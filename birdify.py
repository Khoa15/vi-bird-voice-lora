"""Make the training voice sound like a bird: shift every clip (and ref.wav) up in pitch.
librosa's pitch shift moves pitch and formants together, so the voice gets small and chirpy.
Transcripts are not touched, so the LoRA still learns to read Vietnamese.

    python birdify.py finetune/dataset --steps 9     # overwrites the wavs in place
"""
import argparse, pathlib
import librosa, soundfile as sf

ap = argparse.ArgumentParser()
ap.add_argument("dir"); ap.add_argument("--steps", type=float, default=9)
a = ap.parse_args()
d = pathlib.Path(a.dir)
files = sorted((d / "raw_audio").glob("*.wav")) + [d / "ref.wav"]
for p in files:
    y, sr = librosa.load(p, sr=None, mono=True)
    sf.write(p, librosa.effects.pitch_shift(y, sr=sr, n_steps=a.steps), sr)
print(f"birdified {len(files)} clips (+{a.steps} semitones)")
