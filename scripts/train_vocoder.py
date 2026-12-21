"""STEP 7 (optional, big quality jump). Train the neural vocoder from random weights on LJSpeech audio.

    python scripts/train_vocoder.py --config configs/vocoder.json

Each step:  random 0.37 s audio clips -> mel -> Generator -> fake audio
            1) train the discriminators to tell real from fake
            2) train the generator to (a) match the real mel, (b) fool the discriminators,
               (c) match the discriminators' internal features
It learns from the real mel of real recordings. It does not need ScratchTTS at all.
"""
import argparse, json, pathlib, random, time
import numpy as np, soundfile as sf, torch
import torch.nn.functional as F
from torch.utils.data import DataLoader, Dataset
from torch.utils.tensorboard import SummaryWriter
from scratchtts.audio import SR, HOP, N_MELS
from scratchtts.vocoder import (Generator, Discriminators, MelSpec, discriminator_loss,
                               generator_adversarial_loss, feature_matching_loss)


class RandomSegments(Dataset):
    """Each item is a random `segment`-sample clip from one wav file (zero-padded if the file is shorter)."""

    def __init__(self, paths, segment):
        self.paths, self.segment = paths, segment

    def __len__(self):
        return len(self.paths)

    def __getitem__(self, i):
        frames = sf.info(self.paths[i]).frames
        start = random.randint(0, max(0, frames - self.segment))
        y, sr = sf.read(self.paths[i], start=start, frames=self.segment, dtype="float32", always_2d=False)
        assert sr == SR, f"{self.paths[i]} is {sr} Hz, expected {SR}"
        if y.ndim > 1:
            y = y.mean(1)
        return torch.from_numpy(np.pad(y, (0, self.segment - len(y))))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="configs/vocoder.json")
    parser.add_argument("--resume", default=None, help="e.g. runs/vocoder/last.pt")
    args = parser.parse_args()
    cfg = json.loads(pathlib.Path(args.config).read_text())
    random.seed(cfg["seed"]); np.random.seed(cfg["seed"]); torch.manual_seed(cfg["seed"])
    device = "cuda" if torch.cuda.is_available() else "cpu"
    torch.backends.cudnn.benchmark = True
    run_dir = pathlib.Path(cfg["run_dir"]); (run_dir / "samples").mkdir(parents=True, exist_ok=True)

    wavs = sorted(str(p) for p in pathlib.Path(cfg["wavs_dir"]).glob("*.wav"))
    train_wavs, val_wavs = wavs[:-20], wavs[-20:]                      # keep 20 clips for validation
    assert len(train_wavs) >= cfg["batch_size"], "not enough wav files"
    loader = DataLoader(RandomSegments(train_wavs, cfg["segment"]), batch_size=cfg["batch_size"],
                        shuffle=True, drop_last=True, num_workers=cfg["num_workers"],
                        persistent_workers=cfg["num_workers"] > 0, pin_memory=device == "cuda")

    gen = Generator(N_MELS, cfg["base_channels"]).to(device)
    disc = Discriminators().to(device)
    mel_fn = MelSpec().to(device)
    print("generator parameters:", sum(p.numel() for p in gen.parameters()),
          "| discriminator parameters:", sum(p.numel() for p in disc.parameters()))
    adam = dict(lr=cfg["lr"], betas=(0.8, 0.99))
    opt_g, opt_d = torch.optim.AdamW(gen.parameters(), **adam), torch.optim.AdamW(disc.parameters(), **adam)
    sched_g = torch.optim.lr_scheduler.ExponentialLR(opt_g, cfg["lr_decay"])    # decays once per epoch
    sched_d = torch.optim.lr_scheduler.ExponentialLR(opt_d, cfg["lr_decay"])
    writer = SummaryWriter(run_dir / "tb")

    step, epoch = 0, 0
    if args.resume:
        ck = torch.load(args.resume, map_location=device, weights_only=False)
        gen.load_state_dict(ck["gen"]); disc.load_state_dict(ck["disc"])
        opt_g.load_state_dict(ck["opt_g"]); opt_d.load_state_dict(ck["opt_d"])
        sched_g.load_state_dict(ck["sched_g"]); sched_d.load_state_dict(ck["sched_d"])
        step, epoch = ck["step"], ck["epoch"]

    @torch.no_grad()
    def validate():
        """Mel error of generated vs real audio on held-out clips (lower is better), plus a listening sample."""
        gen.eval()
        errors = []
        for k, path in enumerate(val_wavs):
            y = torch.from_numpy(sf.read(path, dtype="float32")[0][: 4 * SR]).to(device)[None]
            mel = mel_fn(y)
            fake = gen(mel)[:, 0]
            n = min(mel.shape[-1], mel_fn(fake).shape[-1])
            errors.append(F.l1_loss(mel_fn(fake)[..., :n], mel[..., :n]).item())
            if k == 0:
                sf.write(run_dir / "samples" / f"step_{step:07d}.wav", fake[0].cpu().numpy(), SR)
                if step == cfg["save_every"] or not (run_dir / "samples" / "real_0.wav").exists():
                    sf.write(run_dir / "samples" / "real_0.wav", y[0].cpu().numpy(), SR)
        gen.train()
        return float(np.mean(errors))

    seg_frames = cfg["segment"] // HOP
    gen.train(); disc.train()
    last_log = time.time()
    while step < cfg["max_steps"]:
        for wav in loader:
            wav = wav.to(device, non_blocking=True)                    # [B, L]
            with torch.no_grad():
                mel = mel_fn(wav)[..., :seg_frames]                    # [B, 80, L/256]  (drop the extra centre frame)
            fake = gen(mel)                                            # [B, 1, L]
            real = wav.unsqueeze(1)

            # 1) discriminators: real -> 1, fake -> 0
            real_scores, fake_scores, _, _ = disc(real, fake.detach())
            loss_d = discriminator_loss(real_scores, fake_scores)
            opt_d.zero_grad(set_to_none=True); loss_d.backward(); opt_d.step()

            # 2) generator: match the mel, fool the discriminators, match their features
            real_scores, fake_scores, real_maps, fake_maps = disc(real, fake)
            loss_mel = F.l1_loss(mel_fn(fake[:, 0])[..., :seg_frames], mel)
            loss_adv = generator_adversarial_loss(fake_scores)
            loss_fm = feature_matching_loss(real_maps, fake_maps)
            loss_g = cfg["mel_weight"] * loss_mel + loss_adv + cfg["fm_weight"] * loss_fm
            opt_g.zero_grad(set_to_none=True); loss_g.backward(); opt_g.step()
            step += 1

            if step % cfg["log_every"] == 0:
                speed = cfg["log_every"] / (time.time() - last_log); last_log = time.time()
                print(f"step {step:7d}  mel={loss_mel.item():.4f}  adv={loss_adv.item():.3f}  "
                      f"fm={loss_fm.item():.3f}  disc={loss_d.item():.3f}  {speed:.1f} steps/s", flush=True)
                for name, v in (("mel", loss_mel), ("adv", loss_adv), ("fm", loss_fm), ("disc", loss_d)):
                    writer.add_scalar("train/" + name, v.item(), step)
            if step % cfg["save_every"] == 0 or step >= cfg["max_steps"]:
                val = validate()
                writer.add_scalar("valid/mel_l1", val, step)
                print(f"== step {step}: validation mel L1 = {val:.4f}  (sample: {run_dir}/samples/step_{step:07d}.wav)", flush=True)
                state = {"gen": gen.state_dict(), "disc": disc.state_dict(), "opt_g": opt_g.state_dict(),
                         "opt_d": opt_d.state_dict(), "sched_g": sched_g.state_dict(), "sched_d": sched_d.state_dict(),
                         "step": step, "epoch": epoch, "config": cfg}
                torch.save(state, run_dir / "last.pt")
                torch.save({"gen": gen.state_dict(), "config": cfg, "step": step}, run_dir / f"generator_{step:07d}.pt")
            if step >= cfg["max_steps"]:
                break
        epoch += 1
        sched_g.step(); sched_d.step()
    writer.close()


if __name__ == "__main__":
    main()
