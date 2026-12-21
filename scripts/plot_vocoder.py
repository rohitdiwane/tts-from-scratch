"""Plot vocoder progress from the downloaded samples (and optionally the TensorBoard logs).

    python scripts/plot_vocoder.py --samples ~/Downloads/vocoder_samples [--tb runs/vocoder/tb] --out progress.png

Self-contained (needs numpy, librosa, soundfile, matplotlib). Error = mean |log-mel difference| against
real_0.wav, the same clip every step_*.wav was made from. LOWER IS BETTER. It is not a listening score.
"""
import argparse, pathlib, re
import numpy as np, soundfile as sf, librosa
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

SR = 22050


def log_mel(y):                                   # same settings as training (scratchtts/audio.py)
    mel = librosa.feature.melspectrogram(y=y, sr=SR, n_fft=1024, hop_length=256, win_length=1024,
                                         n_mels=80, fmin=40, fmax=SR / 2, power=1.0)
    return np.log(np.maximum(mel, 1e-5))          # [80, T]


def load(path):
    y, sr = sf.read(path, dtype="float32")
    assert sr == SR, f"{path} is {sr} Hz"
    return y.mean(1) if y.ndim > 1 else y


parser = argparse.ArgumentParser()
parser.add_argument("--samples", required=True, help="folder with real_0.wav and step_*.wav")
parser.add_argument("--tb", default=None, help="TensorBoard folder (runs/vocoder/tb) for the validation curve")
parser.add_argument("--out", default="progress.png")
args = parser.parse_args()

folder = pathlib.Path(args.samples).expanduser()
real = log_mel(load(folder / "real_0.wav"))
steps = sorted(int(re.search(r"step_(\d+)", p.name).group(1)) for p in folder.glob("step_*.wav"))
assert steps, "no step_*.wav files found"
mels = {s: log_mel(load(folder / f"step_{s:07d}.wav")) for s in steps}
errors = []
for s in steps:
    n = min(real.shape[1], mels[s].shape[1])
    errors.append(float(np.abs(real[:, :n] - mels[s][:, :n]).mean()))
print("step      mel L1 vs real (lower = closer)")
for s, e in zip(steps, errors):
    print(f"{s:7d}   {e:.4f}")

valid = None
if args.tb:
    try:
        from tensorboard.backend.event_processing.event_accumulator import EventAccumulator
        ea = EventAccumulator(str(pathlib.Path(args.tb).expanduser()), size_guidance={"scalars": 0}); ea.Reload()
        valid = [(e.step, e.value) for e in ea.Scalars("valid/mel_l1")]
        train = [(e.step, e.value) for e in ea.Scalars("train/mel")]
    except Exception as exc:
        print("TensorBoard logs not used:", exc)

pick = sorted({0, len(steps) // 2, len(steps) - 1})
fig = plt.figure(figsize=(13, 8))
gs = fig.add_gridspec(2, max(2, len(pick) + 1), height_ratios=[1, 1.1])
ax = fig.add_subplot(gs[0, : (len(pick) + 1) // 2 or 1])
ax.plot(steps, errors, "o-", color="tab:blue")
ax.set_title("Sample error vs real_0.wav (lower = closer)"); ax.set_xlabel("training step"); ax.set_ylabel("mel L1"); ax.grid(alpha=.3)
ax2 = fig.add_subplot(gs[0, (len(pick) + 1) // 2 or 1:])
if valid:
    ax2.plot(*zip(*valid), "o-", color="tab:green", label="validation mel L1 (20 clips)")
    ax2.plot(*zip(*train), color="tab:gray", alpha=.5, lw=.8, label="train mel L1 (noisy)")
    ax2.legend()
    ax2.set_title("Training logs")
else:
    ax2.text(.5, .5, "no TensorBoard logs given\n(use --tb runs/vocoder/tb)", ha="center", va="center"); ax2.set_axis_off()
ax2.set_xlabel("training step"); ax2.grid(alpha=.3)
panels = [("real_0.wav", real)] + [(f"step {steps[i]:,}", mels[steps[i]]) for i in pick]
for j, (title, m) in enumerate(panels):
    a = fig.add_subplot(gs[1, j]); a.imshow(m, origin="lower", aspect="auto", vmin=-11, vmax=real.max())
    a.set_title(title); a.set_xlabel("frame"); a.set_ylabel("mel bin" if j == 0 else "")
plt.tight_layout(); plt.savefig(args.out, dpi=110)
print("Saved", args.out)
