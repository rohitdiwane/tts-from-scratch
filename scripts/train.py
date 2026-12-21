"""STEP 4. Train from random weights.   python scripts/train.py --config configs/base.json"""
import argparse, json, pathlib, random
import numpy as np, torch
from torch.utils.data import DataLoader
from torch.utils.tensorboard import SummaryWriter
from scratchtts.data import FeatureDataset, collate
from scratchtts.model import ScratchTTS, init_weights
from scratchtts.losses import compute_losses

parser = argparse.ArgumentParser()
parser.add_argument("--config", default="configs/base.json")
parser.add_argument("--resume", default=None, help="e.g. runs/acoustic/last.pt")
args = parser.parse_args()

# ---- setup -----------------------------------------------------------------------------
cfg = json.loads(pathlib.Path(args.config).read_text())
random.seed(cfg["seed"]); np.random.seed(cfg["seed"]); torch.manual_seed(cfg["seed"])
device = "cuda" if torch.cuda.is_available() else "cpu"
use_cuda = device == "cuda"
data_dir, run_dir = pathlib.Path(cfg["data_dir"]), pathlib.Path(cfg["run_dir"])
run_dir.mkdir(parents=True, exist_ok=True)
vocab = json.loads((data_dir / "vocab.json").read_text())

loader_args = dict(batch_size=cfg["batch_size"], num_workers=cfg["num_workers"],
                   collate_fn=collate, pin_memory=use_cuda)
train_loader = DataLoader(FeatureDataset(data_dir / "manifest.jsonl", "train"), shuffle=True, **loader_args)
valid_loader = DataLoader(FeatureDataset(data_dir / "manifest.jsonl", "valid"), shuffle=False, **loader_args)
assert len(train_loader.dataset) > 0 and len(valid_loader.dataset) > 0, "need at least ~40 utterances"

model = ScratchTTS(len(vocab), cfg["n_mels"], cfg["hidden"], cfg["encoder_layers"], cfg["dropout"])
model.apply(init_weights).to(device)
print("parameters:", sum(p.numel() for p in model.parameters()))

optimizer = torch.optim.AdamW(model.parameters(), lr=cfg["lr"], weight_decay=cfg["weight_decay"])
warmup = cfg.get("warmup_steps", 500)          # learning rate ramps up over the first steps
scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lambda step: min(1.0, (step + 1) / warmup))
scaler = torch.amp.GradScaler("cuda", enabled=use_cuda)       # needed for mixed precision
writer = SummaryWriter(run_dir / "tb")

best_val, step, first_epoch = float("inf"), 0, 1
if args.resume:
    ck = torch.load(args.resume, map_location=device, weights_only=False)
    model.load_state_dict(ck["model"]); optimizer.load_state_dict(ck["opt"]); scheduler.load_state_dict(ck["sched"])
    best_val, step, first_epoch = ck["best"], ck["step"], ck["epoch"] + 1


def to_device(batch):
    return {k: (v.to(device, non_blocking=True) if torch.is_tensor(v) else v) for k, v in batch.items()}


# ---- training loop ---------------------------------------------------------------------
for epoch in range(first_epoch, cfg["epochs"] + 1):
    model.train()
    epoch_loss = 0.0
    for batch in train_loader:
        batch = to_device(batch)
        optimizer.zero_grad(set_to_none=True)
        with torch.autocast(device_type="cuda", enabled=use_cuda):
            out = model(batch["tokens"], batch["durations"], max_frames=batch["mel"].size(1))
            loss, parts = compute_losses(out, batch, cfg)
        scaler.scale(loss).backward()
        scaler.unscale_(optimizer)
        torch.nn.utils.clip_grad_norm_(model.parameters(), cfg["grad_clip"])
        scaler.step(optimizer); scaler.update(); scheduler.step()
        epoch_loss += loss.item(); step += 1
        if step % cfg["log_every"] == 0:
            writer.add_scalar("train/loss", loss.item(), step)
            for name, value in parts.items():
                writer.add_scalar("train/" + name, value.item(), step)

    # validation: same loss on held-out utterances, no weight updates
    model.eval()
    val_losses = []
    with torch.no_grad():
        for batch in valid_loader:
            batch = to_device(batch)
            out = model(batch["tokens"], batch["durations"], max_frames=batch["mel"].size(1))
            val_losses.append(compute_losses(out, batch, cfg)[0].item())
    val = float(np.mean(val_losses))
    writer.add_scalar("valid/loss", val, epoch)
    best_val = min(best_val, val)

    # checkpoints: last (for resuming), best (lowest validation loss), and every N epochs
    state = {"model": model.state_dict(), "opt": optimizer.state_dict(), "sched": scheduler.state_dict(),
             "vocab": vocab, "config": cfg, "epoch": epoch, "step": step, "best": best_val, "val_loss": val}
    torch.save(state, run_dir / "last.pt")
    if val <= best_val:
        torch.save(state, run_dir / "best.pt")
    if epoch % cfg["save_every"] == 0:
        torch.save(state, run_dir / f"epoch_{epoch:04d}.pt")
    print(f"epoch {epoch:03d}  train={epoch_loss / len(train_loader):.4f}  valid={val:.4f}  best={best_val:.4f}", flush=True)

writer.close()
