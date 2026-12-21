"""The ScratchTTS model, in three steps:

    phoneme ids [B, N]
      1. ENCODER            : each phoneme -> a vector, mixed with its neighbours      [B, C, N]
      2. DURATION PREDICTOR : how many frames should each phoneme last?                [B, N]
      3. LENGTH REGULATOR   : repeat each phoneme vector for its number of frames     [B, C, T]
      4. DECODER            : smooth/refine frames -> mel (80), pitch, voiced?         [B, T, 80]

B = batch, N = phonemes, T = audio frames, C = hidden channels.
Training uses the TRUE durations from the aligner; inference uses PREDICTED ones.
Everything starts from random weights.
"""
import torch
from torch import nn


class ChannelNorm(nn.Module):
    """LayerNorm over the channel dimension of a [B, C, L] tensor.
    Each position is normalized by itself, so padding cannot affect real positions."""

    def __init__(self, channels):
        super().__init__()
        self.norm = nn.LayerNorm(channels)

    def forward(self, x):
        return self.norm(x.transpose(1, 2)).transpose(1, 2)


class ConvBlock(nn.Module):
    """Two 1-D convolutions (each looks at 5 neighbours) with a residual connection.
    `mask` zeroes the padding so a padded batch gives the same result as a single utterance."""

    def __init__(self, channels, dropout):
        super().__init__()
        self.conv1 = nn.Conv1d(channels, channels, 5, padding=2)
        self.conv2 = nn.Conv1d(channels, channels, 5, padding=2)
        self.norm1, self.norm2 = ChannelNorm(channels), ChannelNorm(channels)
        self.act, self.drop = nn.GELU(), nn.Dropout(dropout)

    def forward(self, x, mask):                                   # x: [B, C, L], mask: [B, 1, L]
        h = self.drop(self.act(self.norm1(self.conv1(x * mask))))
        h = self.drop(self.act(self.norm2(self.conv2(h * mask))))
        return (x + h) * mask


def length_regulate(encoded, durations, max_frames=None):
    """Repeat phoneme vector j for durations[j] frames.

    encoded [B, C, N], durations [B, N] (ints) -> frames [B, C, T], frame_mask [B, 1, T]

    Trick: the running total `ends` says where each phoneme stops. Frame t belongs to the
    first phoneme whose end is greater than t. Phonemes with duration 0 are skipped.
    """
    B, C, N = encoded.shape
    ends = durations.cumsum(1)                                    # [B, N]
    total = ends[:, -1]                                           # frames per utterance
    T = int(max_frames) if max_frames is not None else int(total.max())
    T = max(T, 1)
    t = torch.arange(T, device=encoded.device)
    phoneme_of_frame = (t[None, :, None] >= ends[:, None, :]).sum(-1).clamp(max=N - 1)   # [B, T]
    frames = encoded.gather(2, phoneme_of_frame.unsqueeze(1).expand(-1, C, -1))
    mask = (t[None, :] < total[:, None]).unsqueeze(1).to(encoded.dtype)                  # real frames
    return frames * mask, mask


class ScratchTTS(nn.Module):
    def __init__(self, vocab_size, n_mels=80, hidden=192, layers=4, dropout=0.1):
        super().__init__()
        self.embedding = nn.Embedding(vocab_size, hidden, padding_idx=0)
        self.encoder = nn.ModuleList([ConvBlock(hidden, dropout) for _ in range(layers)])
        self.duration_conv = nn.Conv1d(hidden, hidden, 3, padding=1)
        self.duration_out = nn.Conv1d(hidden, 1, 1)
        self.frame_in = nn.Linear(hidden, hidden)
        self.decoder = nn.ModuleList([ConvBlock(hidden, dropout) for _ in range(layers)])
        self.mel_head = nn.Conv1d(hidden, n_mels, 1)
        self.f0_head = nn.Conv1d(hidden, 1, 1)
        self.voicing_head = nn.Conv1d(hidden, 1, 1)

    def forward(self, tokens, durations=None, max_frames=None):
        # 1. Encoder
        token_mask = (tokens != 0).unsqueeze(1).float()                       # [B, 1, N]
        x = self.embedding(tokens).transpose(1, 2) * token_mask               # [B, C, N]
        for block in self.encoder:
            x = block(x, token_mask)

        # 2. Duration predictor (predicts log(1 + frames))
        duration_log = self.duration_out(
            torch.nn.functional.gelu(self.duration_conv(x) * token_mask)).squeeze(1)

        if durations is None:                                   # inference: use predicted durations
            durations = torch.clamp(torch.round(torch.expm1(duration_log.float())), 1, 400).long()
            durations = durations * (tokens > 2).long()         # BOS/EOS/padding get 0 frames

        # 3. Length regulator
        x, frame_mask = length_regulate(x, durations.long(), max_frames)

        # 4. Decoder
        x = self.frame_in(x.transpose(1, 2)).transpose(1, 2) * frame_mask
        for block in self.decoder:
            x = block(x, frame_mask)

        return {"duration_log": duration_log,                    # [B, N]
                "mel": self.mel_head(x).transpose(1, 2),         # [B, T, 80]
                "f0": self.f0_head(x).squeeze(1),                # [B, T]
                "voicing": self.voicing_head(x).squeeze(1),      # [B, T] (logits)
                "durations": durations}


def init_weights(m):
    if isinstance(m, (nn.Conv1d, nn.Linear)):
        nn.init.xavier_uniform_(m.weight)
        if m.bias is not None:
            nn.init.zeros_(m.bias)
