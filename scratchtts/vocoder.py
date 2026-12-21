"""Neural vocoder: mel spectrogram -> waveform (a compact HiFi-GAN-style GAN).

Griffin-Lim has to GUESS the phase of the waveform, which gives the buzzy/robotic sound.
Here a neural network (the GENERATOR) learns to turn a mel spectrogram into audio, while
DISCRIMINATORS learn to tell its audio from real recordings. Training them against each
other (a GAN) pushes the generator to produce realistic, voiced, un-buzzy sound.

    mel [B, 80, T]  --Generator-->  waveform [B, 1, T * 256]

Everything here starts from random weights.
"""
import librosa
import torch
import torch.nn.functional as F
from torch import nn
from torch.nn.utils.parametrizations import weight_norm   # makes GAN training more stable

from scratchtts.audio import SR, N_FFT, HOP, N_MELS, FMIN


# ---------------------------------------------------------------------------------------
# Mel spectrogram in PyTorch (so the loss can be computed on the GPU, with gradients).
# It matches scratchtts.audio.acoustic_features exactly: same filters, same log floor.
# ---------------------------------------------------------------------------------------
class MelSpec(nn.Module):
    def __init__(self):
        super().__init__()
        basis = librosa.filters.mel(sr=SR, n_fft=N_FFT, n_mels=N_MELS, fmin=FMIN, fmax=SR / 2)
        self.register_buffer("basis", torch.tensor(basis, dtype=torch.float32))   # [80, 513]
        self.register_buffer("window", torch.hann_window(N_FFT))

    def forward(self, wav):                                       # wav [B, L] -> log-mel [B, 80, L/256 + 1]
        spec = torch.stft(wav, N_FFT, HOP, N_FFT, self.window, center=True,
                          pad_mode="constant", return_complex=True)
        magnitude = torch.sqrt(spec.real ** 2 + spec.imag ** 2 + 1e-12)
        return torch.log(torch.clamp(self.basis @ magnitude, min=1e-5))


# ---------------------------------------------------------------------------------------
# Generator
# ---------------------------------------------------------------------------------------
class ResBlock(nn.Module):
    """Three dilated conv pairs with skip connections. Different dilations look at different
    time scales (this is what captures both pitch periods and slower structure)."""

    def __init__(self, channels, kernel, dilations=(1, 3, 5)):
        super().__init__()
        self.convs1 = nn.ModuleList([weight_norm(nn.Conv1d(channels, channels, kernel, dilation=d,
                                                           padding=(kernel - 1) * d // 2)) for d in dilations])
        self.convs2 = nn.ModuleList([weight_norm(nn.Conv1d(channels, channels, kernel,
                                                           padding=(kernel - 1) // 2)) for _ in dilations])

    def forward(self, x):
        for conv1, conv2 in zip(self.convs1, self.convs2):
            x = x + conv2(F.leaky_relu(conv1(F.leaky_relu(x, 0.1)), 0.1))
        return x


class Generator(nn.Module):
    """Upsample the mel 256x in four steps (8 * 8 * 2 * 2 = 256 = one mel frame's hop).
    After each upsampling, average three ResBlocks with different kernel sizes."""

    def __init__(self, n_mels=N_MELS, base_channels=256, rates=(8, 8, 2, 2), kernels=(16, 16, 4, 4),
                 res_kernels=(3, 7, 11)):
        super().__init__()
        self.pre = weight_norm(nn.Conv1d(n_mels, base_channels, 7, padding=3))
        self.ups, self.blocks = nn.ModuleList(), nn.ModuleList()
        channels = base_channels
        for rate, kernel in zip(rates, kernels):
            self.ups.append(weight_norm(nn.ConvTranspose1d(channels, channels // 2, kernel, rate,
                                                           padding=(kernel - rate) // 2)))
            channels //= 2
            self.blocks.append(nn.ModuleList([ResBlock(channels, k) for k in res_kernels]))
        self.post = weight_norm(nn.Conv1d(channels, 1, 7, padding=3))

    def forward(self, mel):                                       # [B, 80, T] -> [B, 1, T*256]
        x = self.pre(mel)
        for up, blocks in zip(self.ups, self.blocks):
            x = up(F.leaky_relu(x, 0.1))
            x = sum(block(x) for block in blocks) / len(blocks)
        return torch.tanh(self.post(F.leaky_relu(x, 0.1)))


# ---------------------------------------------------------------------------------------
# Discriminators: each returns a score per audio region (high = "looks real") and the
# intermediate feature maps (used by the feature-matching loss).
# ---------------------------------------------------------------------------------------
class PeriodDiscriminator(nn.Module):
    """Folds the waveform into a [time/period, period] grid, so it can spot periodic
    structure (like voice pitch) at one specific period."""

    def __init__(self, period):
        super().__init__()
        self.period = period
        ch = [1, 16, 64, 256, 512]
        self.convs = nn.ModuleList(
            [weight_norm(nn.Conv2d(ch[i], ch[i + 1], (5, 1), (3, 1), padding=(2, 0))) for i in range(4)]
            + [weight_norm(nn.Conv2d(512, 512, (5, 1), 1, padding=(2, 0)))])
        self.post = weight_norm(nn.Conv2d(512, 1, (3, 1), padding=(1, 0)))

    def forward(self, x):                                         # x [B, 1, L]
        b, c, t = x.shape
        if t % self.period:
            x = F.pad(x, (0, self.period - t % self.period), "reflect")
            t = x.shape[2]
        x = x.view(b, c, t // self.period, self.period)
        feature_maps = []
        for conv in self.convs:
            x = F.leaky_relu(conv(x), 0.1)
            feature_maps.append(x)
        x = self.post(x)
        feature_maps.append(x)
        return x.flatten(1), feature_maps


class ScaleDiscriminator(nn.Module):
    """Looks at the raw waveform with strided convolutions (one copy per time scale)."""

    def __init__(self):
        super().__init__()
        spec = [(1, 64, 15, 1, 1), (64, 64, 41, 2, 4), (64, 128, 41, 2, 16), (128, 256, 41, 4, 16),
                (256, 512, 41, 4, 16), (512, 512, 41, 1, 16), (512, 512, 5, 1, 1)]   # in, out, kernel, stride, groups
        self.convs = nn.ModuleList([weight_norm(nn.Conv1d(i, o, k, s, padding=k // 2, groups=g))
                                    for i, o, k, s, g in spec])
        self.post = weight_norm(nn.Conv1d(512, 1, 3, padding=1))

    def forward(self, x):
        feature_maps = []
        for conv in self.convs:
            x = F.leaky_relu(conv(x), 0.1)
            feature_maps.append(x)
        x = self.post(x)
        feature_maps.append(x)
        return x.flatten(1), feature_maps


class Discriminators(nn.Module):
    """Five period discriminators + three scale discriminators."""

    def __init__(self, periods=(2, 3, 5, 7, 11)):
        super().__init__()
        self.discs = nn.ModuleList([PeriodDiscriminator(p) for p in periods] + [ScaleDiscriminator() for _ in range(3)])
        self.n_period = len(periods)
        self.pool = nn.AvgPool1d(4, 2, padding=2)

    def _run(self, wav):
        scores, fmaps = [], []
        for i, disc in enumerate(self.discs):
            if i > self.n_period:                                  # 2nd and 3rd scale discs see a downsampled signal
                wav = self.pool(wav)
            score, fmap = disc(wav)
            scores.append(score); fmaps.append(fmap)
        return scores, fmaps

    def forward(self, real, fake):
        real_scores, real_maps = self._run(real)
        fake_scores, fake_maps = self._run(fake)
        return real_scores, fake_scores, real_maps, fake_maps


# ---------------------------------------------------------------------------------------
# GAN losses (least-squares GAN, as in the original HiFi-GAN)
# ---------------------------------------------------------------------------------------
def discriminator_loss(real_scores, fake_scores):
    """Discriminator wants real -> 1 and fake -> 0."""
    return sum(((1 - r) ** 2).mean() + (g ** 2).mean() for r, g in zip(real_scores, fake_scores))


def generator_adversarial_loss(fake_scores):
    """Generator wants the discriminators to say fake -> 1."""
    return sum(((1 - g) ** 2).mean() for g in fake_scores)


def feature_matching_loss(real_maps, fake_maps):
    """Make the discriminators' internal features for fake audio look like those for real audio."""
    loss = 0
    for real_list, fake_list in zip(real_maps, fake_maps):
        for r, g in zip(real_list, fake_list):
            loss = loss + (r.detach() - g).abs().mean()
    return loss


@torch.no_grad()
def mel_to_wav(generator, log_mel, device="cpu"):
    """log-mel as produced by ScratchTTS, shape [T, 80] (numpy or tensor) -> numpy waveform."""
    mel = torch.as_tensor(log_mel, dtype=torch.float32, device=device).T.unsqueeze(0)   # [1, 80, T]
    return generator(mel)[0, 0].float().cpu().numpy()
