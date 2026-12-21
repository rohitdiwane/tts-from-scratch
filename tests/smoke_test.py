"""CPU smoke test on synthetic data: python tests/smoke_test.py  (run from repo root)."""
import json, os, pathlib, subprocess, sys, tempfile
import numpy as np, soundfile as sf, torch
from textgrid import TextGrid, IntervalTier
sys.path.insert(0, ".")
from scratchtts.model import ScratchTTS, length_regulate, init_weights
from scratchtts.audio import griffin_lim
sys.path.insert(0, "scripts")
from extract_features import frame_durations

SR = 22050
env = {**os.environ, "PYTHONPATH": "."}

def ref_loop(enc, d, T):          # the original per-phoneme loop, as ground truth
    out = []
    for b in range(enc.size(0)):
        pieces = [enc[b, :, j].unsqueeze(1).expand(-1, int(d[b, j])) for j in range(d.size(1)) if int(d[b, j]) > 0]
        seq = torch.cat(pieces, 1)
        out.append(torch.nn.functional.pad(seq[:, :T], (0, max(0, T - seq.size(1)))))
    return torch.stack(out)

def test_regulator():
    torch.manual_seed(0)
    enc = torch.randn(3, 8, 10); d = torch.randint(0, 6, (3, 10)); d[:, 0] = 0; d[:, 1] = 2
    T = int(d.sum(1).max()) + 3
    x, m = length_regulate(enc, d, T)
    assert torch.allclose(x, ref_loop(enc, d, T)), "regulator differs from reference loop"
    assert int(m.sum(-1).max()) == int(d.sum(1).max())
    print("ok regulator == reference loop (incl. zero durations, padding)")

def test_frame_durations():
    iv = [(0, .1, "sil"), (.1, .1004, "AH"), (.1004, .5, "T"), (.5, .9, "sil")]     # tiny phone -> still >=1 frame
    n = int(.9 * SR / 256) + 1
    d = frame_durations(iv, n)
    assert d.sum() == n and (d >= 1).all(), d
    assert abs(int(d[0]) - round(.1 * SR / 256)) <= 1 and abs(int(d[2]) - round((.4) * SR / 256)) <= 2, d   # no drift dumped on one phone
    assert frame_durations(iv, 3) is None
    print("ok cumulative durations:", d.tolist())

def test_padding_invariance():
    torch.manual_seed(1)
    m = ScratchTTS(30, 80, 32, 2, .1).apply(init_weights).eval()
    for mod in m.modules():                       # make biases non-trivial
        if hasattr(mod, "bias") and mod.bias is not None and mod.bias.dim() == 1: torch.nn.init.normal_(mod.bias, 0, .3)
    a = torch.tensor([[1, 5, 6, 7, 8, 2]]); da = torch.tensor([[0, 3, 4, 2, 5, 0]])
    b = torch.tensor([[1, 9, 10, 11, 12, 13, 14, 15, 2]]); db = torch.tensor([[0, 4, 4, 4, 4, 4, 4, 4, 0]])
    with torch.no_grad():
        solo = m(a, da)["mel"][0]
        pad_a = torch.nn.functional.pad(a, (0, 3)); pad_d = torch.nn.functional.pad(da, (0, 3))
        batch = m(torch.cat([pad_a, b]), torch.cat([pad_d, db]))["mel"][0]
    n = int(da.sum())
    assert torch.allclose(solo[:n], batch[:n], atol=1e-5), float((solo[:n] - batch[:n]).abs().max())
    print("ok padded batch == batch-size-1 inference")

def make_corpus(root, n=80):
    corpus = root / "prep/mfa/corpus"; corpus.mkdir(parents=True); ali = root / "aligned"; ali.mkdir()
    rng = np.random.default_rng(0); man = []
    labels = ["HH", "AH", "L", "OW", "W", "ER", "D", "T"]
    for i in range(n):
        uid = f"S{i:03d}"; secs = .6 + .1 * (i % 4); t = np.arange(int(secs * SR)) / SR
        y = (.3 * np.sin(2 * np.pi * (150 + 40 * (i % 3)) * t) * (np.sin(2 * np.pi * 3 * t) > -.3)).astype(np.float32)
        sf.write(corpus / f"{uid}.wav", y, SR); (corpus / f"{uid}.lab").write_text("hello world")
        man.append({"id": uid, "text": "hello world", "wav": str(corpus / f"{uid}.wav")})
        tier = IntervalTier(name="phones", minTime=0, maxTime=secs)
        cuts = np.sort(rng.uniform(.1, secs - .1, 7)); edges = [0, *cuts, secs]
        marks = ["", *rng.choice(labels, 6), ""]               # MFA writes silence as empty marks
        for (s, e), mk in zip(zip(edges[:-1], edges[1:]), marks): tier.add(float(s), float(e), mk)
        tg = TextGrid(); tg.append(tier); tg.write(str(ali / f"{uid}.TextGrid"))
    (root / "prep/manifest.json").write_text(json.dumps(man))

def test_end_to_end():
    with tempfile.TemporaryDirectory() as td:
        root = pathlib.Path(td); make_corpus(root)
        r = subprocess.run([sys.executable, "scripts/extract_features.py", "--prepared", str(root / "prep"),
                            "--alignments", str(root / "aligned"), "--out", str(root / "feat")],
                           env=env, capture_output=True, text=True); print(r.stdout.strip().splitlines()[-1]); assert r.returncode == 0, r.stderr
        cfg = json.load(open("configs/base.json"))
        cfg.update(data_dir=str(root / "feat"), run_dir=str(root / "run"), hidden=32, encoder_layers=2,
                   batch_size=4, epochs=3, num_workers=0, save_every=2, warmup_steps=5, log_every=1)
        json.dump(cfg, open(root / "cfg.json", "w"))
        r = subprocess.run([sys.executable, "scripts/train.py", "--config", str(root / "cfg.json")], env=env, capture_output=True, text=True)
        assert r.returncode == 0, r.stderr[-2000:]; print(r.stdout.strip().splitlines()[-1])
        cfg["epochs"] = 4; json.dump(cfg, open(root / "cfg.json", "w"))
        r = subprocess.run([sys.executable, "scripts/train.py", "--config", str(root / "cfg.json"), "--resume", str(root / "run/last.pt")],
                           env=env, capture_output=True, text=True); assert r.returncode == 0 and "epoch 004" in r.stdout and "epoch 002" not in r.stdout, r.stderr[-1500:]
        print("ok resume continues at epoch 4")
        r = subprocess.run([sys.executable, "scripts/evaluate.py", "--checkpoint", str(root / "run/best.pt"),
                            "--manifest", str(root / "feat/manifest.jsonl"), "--out", str(root / "ev")], env=env, capture_output=True, text=True)
        assert r.returncode == 0, r.stderr[-1500:]; print(r.stdout.strip())
        ck = torch.load(root / "run/best.pt", weights_only=False); vocab = ck["vocab"]
        m = ScratchTTS(len(vocab), 80, 32, 2, .1); m.load_state_dict(ck["model"]); m.eval()
        ids = torch.tensor([[1] + [vocab["sil"], vocab["HH"], vocab["AH"], vocab["sil"]] + [2]])
        with torch.no_grad(): mel = m(ids)["mel"][0].numpy()
        wav = griffin_lim(mel, n_iter=4); assert mel.shape[0] > 0 and np.isfinite(wav).all()
        print("ok free-running synthesis:", mel.shape, "->", wav.shape)

if __name__ == "__main__":
    test_regulator(); test_frame_durations(); test_padding_invariance(); test_end_to_end(); print("ALL OK")
