"""STEP 5. Text -> speech.   python scripts/infer.py --checkpoint runs/acoustic/best.pt --text "Hello." --output out.wav"""
import argparse, pathlib
import torch, soundfile as sf
from scratchtts.text import text_to_phonemes, encode_phonemes
from scratchtts.model import ScratchTTS
from scratchtts.audio import griffin_lim

parser = argparse.ArgumentParser()
parser.add_argument("--checkpoint", required=True)
parser.add_argument("--text", required=True)
parser.add_argument("--output", required=True)
parser.add_argument("--vocoder", default=None, help="generator checkpoint from train_vocoder.py (default: Griffin-Lim)")
args = parser.parse_args()

ck = torch.load(args.checkpoint, map_location="cpu", weights_only=False)
cfg, vocab = ck["config"], ck["vocab"]
model = ScratchTTS(len(vocab), cfg["n_mels"], cfg["hidden"], cfg["encoder_layers"], cfg["dropout"])
model.load_state_dict(ck["model"])
model.eval()

phonemes = text_to_phonemes(args.text)                        # text -> phonemes
tokens = torch.tensor([encode_phonemes(phonemes, vocab)])     # phonemes -> ids
print("phonemes:", phonemes)

with torch.no_grad():
    mel = model(tokens)["mel"][0].numpy()                     # ids -> mel (durations predicted)
if args.vocoder:                                              # mel -> waveform with the neural vocoder
    from scratchtts.vocoder import Generator, mel_to_wav
    vck = torch.load(args.vocoder, map_location="cpu", weights_only=False)
    generator = Generator(base_channels=vck["config"]["base_channels"])
    generator.load_state_dict(vck["gen"]); generator.eval()
    wav = mel_to_wav(generator, mel)
else:                                                         # mel -> waveform with Griffin-Lim (buzzy)
    wav = griffin_lim(mel, sr=cfg["sample_rate"])

pathlib.Path(args.output).parent.mkdir(parents=True, exist_ok=True)
sf.write(args.output, wav, cfg["sample_rate"])
print("Saved", args.output)
