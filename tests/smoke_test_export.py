"""python tests/smoke_test_export.py  (from repo root): export -> reload -> identical output."""
import json, os, pathlib, subprocess, sys, tempfile
import numpy as np, torch
sys.path.insert(0, ".")
from scratchtts.model import ScratchTTS, init_weights
from scratchtts.vocoder import Generator, mel_to_wav
from scratchtts.text import build_vocab, encode_phonemes
from scratchtts.hub import synthesize_phonemes

with tempfile.TemporaryDirectory() as td:
    td = pathlib.Path(td); torch.manual_seed(0)
    vocab = build_vocab(["sil HH AH L OW"]); cfg = json.load(open("configs/base.json")); cfg.update(hidden=32, encoder_layers=2)
    am = ScratchTTS(len(vocab), 80, 32, 2, .1).apply(init_weights).eval()
    torch.save({"model": am.state_dict(), "opt": {"big": torch.zeros(10)}, "vocab": vocab, "config": cfg, "epoch": 7}, td / "best.pt")
    g = Generator(base_channels=16).eval()
    torch.save({"gen": g.state_dict(), "config": {"base_channels": 16}, "step": 123}, td / "gen.pt")
    (td / "m.json").write_text(json.dumps({"test_utterances": 3, "mean_mel_l1": .5, "mean_duration_mae_frames": 1.5, "mean_length_ratio": .97}))
    r = subprocess.run([sys.executable, "scripts/export_for_hub.py", "--acoustic", str(td / "best.pt"), "--vocoder", str(td / "gen.pt"),
                        "--eval", str(td / "m.json"), "--out", str(td / "hub")], env={**os.environ, "PYTHONPATH": "."}, capture_output=True, text=True)
    assert r.returncode == 0, r.stderr[-2000:]; print(r.stdout.strip())
    hub = td / "hub"
    for f in ["acoustic/model.safetensors", "acoustic/vocab.json", "acoustic/config.json", "vocoder/model.safetensors",
              "README.md", "infer_hub.py", "scratchtts/hub.py", "requirements.txt"]:
        assert (hub / f).exists(), f
    assert "opt" not in (hub / "README.md").read_text() and not list(hub.rglob("*.pt")), "training state leaked into export"
    ph = "sil HH AH L OW sil"
    wav, sr = synthesize_phonemes(ph, hub / "acoustic", hub / "vocoder")
    with torch.no_grad():
        mel = am(torch.tensor([encode_phonemes(ph, vocab)]))["mel"][0].numpy()
        ref = mel_to_wav(g, mel)
    assert np.allclose(wav, ref, atol=1e-5) and sr == 22050, "exported model output differs from original"
    card = (hub / "README.md").read_text(); assert "0.970" not in card and "0.97" in card and "your-username" in card
    print("ok export -> safetensors reload -> identical audio; no optimizer state; card filled")
