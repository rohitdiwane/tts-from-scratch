"""Loading the extracted features for training."""
import json
import torch
from torch.utils.data import Dataset
from torch.nn.utils.rnn import pad_sequence


class FeatureDataset(Dataset):
    """One item = one utterance: phoneme ids, frames-per-phoneme, mel, pitch, voicing."""

    def __init__(self, manifest_path, split):                  # split: "train" | "valid" | "test"
        with open(manifest_path) as f:
            rows = [json.loads(line) for line in f if line.strip()]
        self.items = [r for r in rows if r["split"] == split]

    def __len__(self):
        return len(self.items)

    def __getitem__(self, i):
        item = self.items[i]
        feats = torch.load(item["feature"], map_location="cpu", weights_only=True)
        return {"tokens": torch.tensor(item["tokens"]), "durations": feats["durations"],
                "mel": feats["mel"], "f0": feats["f0"], "voiced": feats["voiced"], "id": item["id"]}


def collate(batch):
    """Stack utterances of different lengths into one padded batch (pad value 0)."""
    def pad(key):
        return pad_sequence([x[key] for x in batch], batch_first=True, padding_value=0)

    tokens = pad("tokens")
    return {"tokens": tokens,                                   # [B, n_phonemes]
            "durations": pad("durations"),                      # [B, n_phonemes]  frames per phoneme
            "mel": pad("mel"),                                  # [B, n_frames, 80]
            "f0": pad("f0"), "voiced": pad("voiced"),           # [B, n_frames]
            "token_mask": (tokens != 0).float(),                # 1 for real phonemes, 0 for padding
            "mel_len": torch.tensor([len(x["mel"]) for x in batch]),
            "ids": [x["id"] for x in batch]}
