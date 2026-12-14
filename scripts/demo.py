"""Classify audio files as speech / music / noise with models/best.pt.   Owner: Hamdan

  python scripts/demo.py path/to/file.wav [more.wav ...]
"""
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from sns_audio.predict import load_model, predict_file   # noqa: E402


def main(paths):
    if not paths:
        raise SystemExit(__doc__)
    model = load_model()
    for p in paths:
        r = predict_file(p, model)
        probs = "  ".join(f"{c} {v:.2f}" for c, v in r["probs"].items())
        print(f"{p}: {r['label'].upper():7s} ({probs})  [{r['n_clips']} clip(s)]")


if __name__ == "__main__":
    main(sys.argv[1:])
