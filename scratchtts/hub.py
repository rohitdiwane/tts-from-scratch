"""Load ScratchTTS from the folder produced by scripts/export_for_hub.py (safetensors + json).

    from scratchtts.hub import synthesize
    wav, sr = synthesize("Hello there.", acoustic_dir="acoustic", vocoder_dir="vocoder")
"""
import json, pathlib
import torch
from safetensors.torch import load_file
from scratchtts.model import ScratchTTS
from scratchtts.vocoder import Generator, mel_to_wav
from scratchtts.text import text_to_phonemes, encode_phonemes
from scratchtts.audio import griffin_lim


def load_acoustic(folder):
    folder = pathlib.Path(folder)
    cfg = json.loads((folder / "config.json").read_text())
    vocab = json.loads((folder / "vocab.json").read_text())
    model = ScratchTTS(len(vocab), cfg["n_mels"], cfg["hidden"], cfg["encoder_layers"], cfg["dropout"])
    model.load_state_dict(load_file(folder / "model.safetensors"))
    return model.eval(), vocab, cfg


def load_vocoder(folder):
    folder = pathlib.Path(folder)
    cfg = json.loads((folder / "config.json").read_text())
    gen = Generator(base_channels=cfg["base_channels"])
    gen.load_state_dict(load_file(folder / "model.safetensors"))
    return gen.eval()


@torch.no_grad()
def synthesize_phonemes(phonemes, acoustic_dir, vocoder_dir=None):
    """Phoneme string like 'sil HH AH L OW sil' -> (waveform numpy, sample_rate)."""
    model, vocab, cfg = load_acoustic(acoustic_dir)
    mel = model(torch.tensor([encode_phonemes(phonemes, vocab)]))["mel"][0].numpy()
    if vocoder_dir:
        return mel_to_wav(load_vocoder(vocoder_dir), mel), cfg["sample_rate"]
    return griffin_lim(mel, sr=cfg["sample_rate"]), cfg["sample_rate"]


def synthesize(text, acoustic_dir, vocoder_dir=None):
    """Text -> (waveform numpy, sample_rate). Write numbers as words for best results."""
    return synthesize_phonemes(text_to_phonemes(text), acoustic_dir, vocoder_dir)
