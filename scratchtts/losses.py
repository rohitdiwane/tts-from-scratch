"""Training loss = weighted sum of four simple errors."""
import torch
import torch.nn.functional as F


def frame_mask(lengths, max_len):
    """[B, max_len] float mask: 1 for real frames, 0 for padding."""
    return (torch.arange(max_len, device=lengths.device)[None, :] < lengths[:, None]).float()


def compute_losses(out, batch, cfg):
    token_mask = batch["token_mask"]
    mask = frame_mask(batch["mel_len"], batch["mel"].size(1))          # [B, T]

    # 1. Duration: predicted vs true log(1 + frames) per phoneme.
    dur_target = torch.log1p(batch["durations"].float())
    duration = ((out["duration_log"] - dur_target).abs() * token_mask).sum() / token_mask.sum()

    # 2. Mel: average |predicted - true| over all real frames and all 80 bins.
    mel_err = (out["mel"] - batch["mel"]).abs().mean(-1)               # [B, T]
    mel = (mel_err * mask).sum() / mask.sum()

    # 3. Pitch: only judged on voiced frames (unvoiced frames have no pitch).
    voiced_mask = mask * batch["voiced"]
    f0 = ((out["f0"] - batch["f0"]).abs() * voiced_mask).sum() / (voiced_mask.sum() + 1e-8)

    # 4. Voicing: is this frame voiced? (yes/no classification)
    voicing = (F.binary_cross_entropy_with_logits(out["voicing"], batch["voiced"], reduction="none")
               * mask).sum() / mask.sum()

    total = (cfg["duration_weight"] * duration + cfg["mel_weight"] * mel
             + cfg["f0_weight"] * f0 + cfg["voicing_weight"] * voicing)
    return total, {"duration": duration.detach(), "mel": mel.detach(),
                   "f0": f0.detach(), "voicing": voicing.detach()}
