"""
detector.py - the "AI Detection Engine" box of the flowchart.

Step 1  extract()  : turn 2 seconds of audio into a few numbers (features)
Step 2  heuristic(): rule-based suspicion score (works with no training)
Step 3  score()    : optionally mix in a trained ML model (model.joblib)
Returns a risk from 0 (human) to 100 (cloned).
"""
import os
import numpy as np

SR = 16000                      # sample rate expected everywhere
FEATURES = ["pitch_std", "energy_std", "hf_ratio", "flatness", "pause_ratio"]
MODEL_PATH = os.path.join(os.path.dirname(__file__), "model.joblib")
_model = None


def _frames(x, n=512, hop=256):
    k = 1 + (len(x) - n) // hop
    idx = np.arange(n)[None, :] + hop * np.arange(k)[:, None]
    return x[idx] * np.hanning(n)


def extract(pcm16: np.ndarray) -> dict:
    """pcm16: int16 mono audio at 16 kHz -> dict of features."""
    x = pcm16.astype(np.float32) / 32768.0
    fr = _frames(x)
    mag = np.abs(np.fft.rfft(fr, axis=1)) + 1e-10
    freqs = np.fft.rfftfreq(512, 1 / SR)

    e_db = 10 * np.log10((fr ** 2).mean(axis=1) + 1e-10)    # loudness per frame
    active = e_db > e_db.max() - 30                          # frames with speech
    if active.sum() < 5:                                     # basically silence
        return {"silent": True}

    a = mag[active]
    band = a[:, (freqs >= 300) & (freqs <= 3400)]           # speech band, valid on phone lines too
    flatness = float((np.exp(np.log(band).mean(1)) / band.mean(1)).mean())
    hf_ratio = float(a[:, freqs > 4000].sum() / a.sum())
    energy_std = float(e_db[active].std())
    pause_ratio = float(1 - active.mean())

    # pitch: autocorrelation on each active frame (lag 40..228 = 70..400 Hz)
    f0 = []
    for f in fr[active]:
        ac = np.fft.irfft(np.abs(np.fft.rfft(f, 1024)) ** 2)[:240]
        if ac[0] <= 0:
            continue
        lag = 40 + int(np.argmax(ac[40:240]))
        if ac[lag] / ac[0] > 0.3:                            # voiced frame
            f0.append(SR / lag)
    pitch_std = float(np.std(12 * np.log2(f0))) if len(f0) > 8 else 3.0

    return dict(silent=False, pitch_std=pitch_std, energy_std=energy_std,
                hf_ratio=hf_ratio, flatness=flatness, pause_ratio=pause_ratio)


def _clip(v):
    return float(np.clip(v, 0, 1))


def heuristic(f: dict, narrowband: bool = False) -> float:
    """0..1 suspicion. Synthetic speech tends to be too smooth/steady.
    narrowband=True for 8 kHz phone audio: no high frequencies exist, so skip that signal."""
    s_pitch = _clip(1 - f["pitch_std"] / 3.0)       # real voices wobble in pitch
    s_energy = _clip(1 - f["energy_std"] / 12.0)    # real voices vary in loudness
    s_hf = _clip((0.03 - f["hf_ratio"]) / 0.03)     # missing high frequencies
    s_flat = _clip((0.02 - f["flatness"]) / 0.02)   # overly tonal spectrum
    if narrowband:
        return 0.45 * s_pitch + 0.35 * s_energy + 0.20 * s_flat
    return 0.35 * s_pitch + 0.30 * s_energy + 0.20 * s_hf + 0.15 * s_flat


def _load_model():
    global _model
    if _model is None and os.path.exists(MODEL_PATH):
        import joblib
        _model = joblib.load(MODEL_PATH)
    return _model


def score(pcm16: np.ndarray, narrowband: bool = False):
    """Returns (risk 0-100, features) for one audio window."""
    f = extract(pcm16)
    if f["silent"]:
        return None, f
    h = heuristic(f, narrowband)
    m = None if narrowband else _load_model()       # model is trained on wideband audio
    if m is not None:                                # fuse ML + rules
        p = float(m.predict_proba([[f[k] for k in FEATURES]])[0, 1])
        h = 0.6 * p + 0.4 * h
    return round(100 * h, 1), f


def level(risk: float) -> str:
    return "safe" if risk < 35 else "warn" if risk < 60 else "verify" if risk < 80 else "block"
