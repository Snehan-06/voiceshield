"""
train.py - optional. Teaches the detector from real examples.
Put 16 kHz mono 16-bit .wav files in:
    data/real/   (genuine human speech)   data/fake/  (cloned / TTS speech)
(ASVspoof 2019 LA and WaveFake can be converted to this layout.)
Run:  python train.py     -> creates model.joblib, which detector.py loads automatically.
"""
import glob, joblib
import numpy as np
from scipy.io import wavfile
from sklearn.ensemble import GradientBoostingClassifier
from sklearn.model_selection import cross_val_score
from detector import extract, FEATURES, SR

X, y = [], []
for label, folder in [(0, "data/real"), (1, "data/fake")]:
    for path in glob.glob(f"{folder}/*.wav"):
        rate, audio = wavfile.read(path)
        if rate != SR or audio.ndim != 1:
            print("skip (need 16 kHz mono):", path)
            continue
        for i in range(0, len(audio) - 2 * SR, SR):          # 2 s windows, 1 s hop
            f = extract(audio[i:i + 2 * SR])
            if not f["silent"]:
                X.append([f[k] for k in FEATURES]); y.append(label)

print(f"{len(X)} windows")
model = GradientBoostingClassifier()
print("cross-val accuracy:", cross_val_score(model, X, y, cv=5).mean())
model.fit(X, y)
joblib.dump(model, "model.joblib")
print("saved model.joblib")
