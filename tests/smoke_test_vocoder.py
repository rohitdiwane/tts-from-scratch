"""CPU smoke test for the vocoder: python tests/smoke_test_vocoder.py  (run from repo root)."""
import json, os, pathlib, subprocess, sys, tempfile
import numpy as np, soundfile as sf, torch
sys.path.insert(0, ".")
from scratchtts.audio import SR, HOP, acoustic_features
from scratchtts.vocoder import Generator, Discriminators, MelSpec, mel_to_wav

env = {**os.environ, "PYTHONPATH": "."}

def test_mel_matches_librosa():
    rng = np.random.default_rng(0)
    y = (0.3 * np.sin(2 * np.pi * 220 * np.arange(SR) / SR) + 0.05 * rng.standard_normal(SR)).astype(np.float32)
    ref, _, _ = acoustic_features(y)                                  # [T, 80] from librosa
    mine = MelSpec()(torch.from_numpy(y)[None])[0].T.numpy()          # [T, 80] from torch
    assert ref.shape == mine.shape, (ref.shape, mine.shape)
    err = np.abs(ref - mine).max()
    assert err < 1e-2, f"torch mel differs from training features: {err}"
    print(f"ok torch mel == librosa mel (max abs diff {err:.1e})")

def test_shapes():
    g = Generator(base_channels=32).eval()
    mel = torch.randn(2, 80, 20)
    out = g(mel)
    assert out.shape == (2, 1, 20 * HOP) and out.abs().max() <= 1, out.shape
    d = Discriminators()
    r, f, rm, fm = d(out, out)
    assert len(r) == 8 and len(rm) == 8
    wav = mel_to_wav(g, np.random.randn(20, 80).astype(np.float32))
    assert wav.shape == (20 * HOP,)
    print("ok generator maps [B,80,T] -> [B,1,T*256]; 8 discriminators; mel_to_wav works")

def test_training_runs():
    with tempfile.TemporaryDirectory() as td:
        root = pathlib.Path(td); (root / "wavs").mkdir()
        t = np.arange(SR) / SR
        for i in range(28):                                           # 20 are held out for validation
            sf.write(root / "wavs" / f"W{i:03d}.wav", (0.3 * np.sin(2 * np.pi * (120 + 7 * i) * t)).astype(np.float32), SR)
        cfg = json.load(open("configs/vocoder.json"))
        cfg.update(wavs_dir=str(root / "wavs"), run_dir=str(root / "run"), base_channels=32, segment=2048,
                   batch_size=4, num_workers=0, max_steps=4, log_every=2, save_every=2)
        json.dump(cfg, open(root / "cfg.json", "w"))
        r = subprocess.run([sys.executable, "scripts/train_vocoder.py", "--config", str(root / "cfg.json")],
                           env=env, capture_output=True, text=True)
        assert r.returncode == 0, r.stderr[-2500:]
        assert (root / "run/last.pt").exists() and (root / "run/generator_0000004.pt").exists()
        assert (root / "run/samples/step_0000004.wav").exists()
        print(r.stdout.strip().splitlines()[-1])
        cfg["max_steps"] = 6; json.dump(cfg, open(root / "cfg.json", "w"))
        r = subprocess.run([sys.executable, "scripts/train_vocoder.py", "--config", str(root / "cfg.json"),
                            "--resume", str(root / "run/last.pt")], env=env, capture_output=True, text=True)
        assert r.returncode == 0 and "step       6" in r.stdout and "step       2" not in r.stdout, (r.stdout[-800:], r.stderr[-1500:])
        ck = torch.load(root / "run/generator_0000006.pt", weights_only=False)
        g = Generator(base_channels=ck["config"]["base_channels"]); g.load_state_dict(ck["gen"])
        print("ok train -> checkpoint -> resume -> reload generator")

if __name__ == "__main__":
    test_mel_matches_librosa(); test_shapes(); test_training_runs(); print("VOCODER ALL OK")
