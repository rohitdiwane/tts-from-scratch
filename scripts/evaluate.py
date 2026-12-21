"""STEP 6. Measure the model on the held-out test split."""
import argparse, json, pathlib
import numpy as np, torch
from torch.utils.data import DataLoader
from scratchtts.data import FeatureDataset, collate
from scratchtts.model import ScratchTTS

parser = argparse.ArgumentParser()
parser.add_argument("--checkpoint", required=True)
parser.add_argument("--manifest", required=True)
parser.add_argument("--out", required=True)
args = parser.parse_args()

ck = torch.load(args.checkpoint, map_location="cpu", weights_only=False)
cfg = ck["config"]
model = ScratchTTS(len(ck["vocab"]), cfg["n_mels"], cfg["hidden"], cfg["encoder_layers"], cfg["dropout"])
model.load_state_dict(ck["model"])
model.eval()
loader = DataLoader(FeatureDataset(args.manifest, "test"), batch_size=1, collate_fn=collate)

rows = []
with torch.no_grad():
    for b in loader:
        # (a) Mel error when the model is GIVEN the true durations
        out = model(b["tokens"], b["durations"], max_frames=b["mel"].size(1))
        mel_l1 = (out["mel"] - b["mel"]).abs().mean().item()
        # (b) How wrong are the predicted durations (in frames, per real phoneme)?
        predicted = torch.clamp(torch.round(torch.expm1(out["duration_log"])), min=1)
        real_phonemes = b["tokens"] > 2
        dur_mae = (predicted - b["durations"].float()).abs()[real_phonemes].mean().item()
        # (c) Does free-running synthesis give the right total length?
        length_ratio = model(b["tokens"])["durations"].sum().item() / max(int(b["durations"].sum()), 1)
        rows.append({"id": b["ids"][0], "mel_l1": mel_l1, "dur_mae_frames": dur_mae, "len_ratio": length_ratio})

summary = {"test_utterances": len(rows),
           "mean_mel_l1": float(np.mean([r["mel_l1"] for r in rows])),
           "mean_duration_mae_frames": float(np.mean([r["dur_mae_frames"] for r in rows])),
           "mean_length_ratio": float(np.mean([r["len_ratio"] for r in rows])),
           "utterances": rows,
           "note": "Not MOS/UTMOS/WER. For WER, synthesize test sentences and score them with an external ASR."}
out_dir = pathlib.Path(args.out)
out_dir.mkdir(parents=True, exist_ok=True)
(out_dir / "metrics.json").write_text(json.dumps(summary, indent=2))
print({k: v for k, v in summary.items() if k not in ("utterances", "note")})
