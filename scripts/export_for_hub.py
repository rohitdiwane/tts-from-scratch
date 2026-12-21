"""Package trained checkpoints for the Hugging Face Hub (weights only, as safetensors).

    python scripts/export_for_hub.py --acoustic runs/acoustic/best.pt \
        --vocoder runs/vocoder/generator_0100000.pt --eval runs/acoustic/eval/metrics.json \
        --out hub_export --repo-id your-username/tts-from-scratch

Writes a self-contained folder: acoustic/, vocoder/, the scratchtts/ code, infer_hub.py,
requirements.txt and a README.md model card. Nothing is uploaded. Read the card first.
"""
import argparse, json, pathlib, shutil
import torch
from safetensors.torch import save_file

ACOUSTIC_KEYS = ["n_mels", "hidden", "encoder_layers", "dropout", "sample_rate", "n_fft", "hop_length", "win_length", "fmin", "fmax"]


def clean(state_dict):
    return {k: v.detach().cpu().contiguous() for k, v in state_dict.items()}


parser = argparse.ArgumentParser()
parser.add_argument("--acoustic", required=True)
parser.add_argument("--vocoder", required=True, help="generator_<step>.pt from train_vocoder.py")
parser.add_argument("--eval", default=None, help="metrics.json from evaluate.py")
parser.add_argument("--out", default="hub_export")
parser.add_argument("--repo-id", default="your-username/tts-from-scratch")
parser.add_argument("--license", default="mit", help="license id for the card header; add a matching LICENSE file yourself")
args = parser.parse_args()
root = pathlib.Path(args.out); root.mkdir(parents=True, exist_ok=True)

# ---- acoustic model ------------------------------------------------------------------------
ac = torch.load(args.acoustic, map_location="cpu", weights_only=False)
(root / "acoustic").mkdir(exist_ok=True)
save_file(clean(ac["model"]), root / "acoustic/model.safetensors")
(root / "acoustic/vocab.json").write_text(json.dumps(ac["vocab"], indent=2))
(root / "acoustic/config.json").write_text(json.dumps({k: ac["config"][k] for k in ACOUSTIC_KEYS if k in ac["config"]}, indent=2))
ac_params = sum(v.numel() for v in ac["model"].values())

# ---- vocoder -------------------------------------------------------------------------------
vo = torch.load(args.vocoder, map_location="cpu", weights_only=False)
(root / "vocoder").mkdir(exist_ok=True)
save_file(clean(vo["gen"]), root / "vocoder/model.safetensors")
(root / "vocoder/config.json").write_text(json.dumps({"base_channels": vo["config"]["base_channels"], "n_mels": 80}, indent=2))
vo_params = sum(v.numel() for k, v in vo["gen"].items())

# ---- code ------------------------------------------------------------------------------------
shutil.copytree("scratchtts", root / "scratchtts", dirs_exist_ok=True, ignore=shutil.ignore_patterns("__pycache__"))
shutil.copy("scripts/infer_hub.py", root / "infer_hub.py")
shutil.copy("requirements.txt", root / "requirements.txt")

# ---- model card --------------------------------------------------------------------------------
if args.eval and pathlib.Path(args.eval).exists():
    m = json.loads(pathlib.Path(args.eval).read_text())
    metrics = (f"| Test utterances | {m['test_utterances']} |\n| Mel L1 (teacher-forced, log-mel) | {m['mean_mel_l1']:.3f} |\n"
               f"| Duration error (frames per phoneme, ~11.6 ms each) | {m['mean_duration_mae_frames']:.2f} |\n"
               f"| Free-running length ratio (1.0 = natural pace) | {m['mean_length_ratio']:.2f} |")
else:
    metrics = "| (evaluation not provided) | |"
card = f"""---
license: {args.license}
language: en
pipeline_tag: text-to-speech
tags: [text-to-speech, tts, hifigan, ljspeech, from-scratch]
datasets: [keithito/lj_speech]
---

# tts-from-scratch (LJSpeech)

A small, single-speaker English text-to-speech research baseline. **Every weight was trained from
random initialization**; no pretrained TTS, vocoder or language-model weights were used.

* **Acoustic model** ({ac_params / 1e6:.2f}M params): phonemes -> duration -> mel spectrogram (80 bins, 22.05 kHz, hop 256).
* **Vocoder** ({vo_params / 1e6:.2f}M-param generator, HiFi-GAN-style, trained {vo.get('step', '?')} steps): mel -> waveform.
* **Pipeline:** text -> g2p-en phonemes -> ScratchTTS -> neural vocoder. Training labels (phone durations)
  came from Montreal Forced Aligner; the aligner is not used at inference.

## Usage
```bash
pip install -r requirements.txt
python -c "import nltk; [nltk.download(x) for x in ('averaged_perceptron_tagger_eng','cmudict')]"
huggingface-cli download {args.repo_id} --local-dir tts-from-scratch && cd tts-from-scratch
python infer_hub.py --text "Hello, how are you doing today?" --output out.wav
```
Write numbers as words ("nineteen ninety nine"); digits are read unreliably.

## Training data and procedure
LJSpeech 1.1 (13,100 clips, one female speaker, public-domain LibriVox recordings). Random 95/2.5/2.5
train/valid/test split by utterance. Acoustic model: {ac.get('epoch', '?')} epochs, batch {ac['config'].get('batch_size', '?')},
AdamW, L1 mel + duration + pitch + voicing losses. Vocoder: mel L1 + feature matching + least-squares GAN loss
on random 0.37 s clips of real audio.

## Evaluation (held-out test split)
| Metric | Value |
|---|---|
{metrics}

Mel L1 is an acoustic reconstruction error, not a quality score. No MOS, UTMOS or WER was measured; no
comparison with other systems is claimed.

## Limitations
* English only, one speaker. This is not a voice-cloning system.
* Intonation is flat and robotic: the acoustic model regresses mels with L1, which averages possible pitches.
* The vocoder was trained on real mels, so audio from the acoustic model's smoother mels can sound slightly dull.
* Numbers, abbreviations and rare words depend on g2p-en and are often wrong.

## Responsible use
The output imitates the voice of a real LibriVox reader (the LJSpeech speaker). Label generated audio as
synthetic and do not present it as a recording of a real person or use it to deceive.

## Acknowledgements
LJSpeech dataset by Keith Ito and Linda Johnson (public domain). Vocoder design follows HiFi-GAN (Kong et al., 2020).
"""
(root / "README.md").write_text(card)
print(f"Exported to {root}/  (acoustic {ac_params/1e6:.2f}M params, vocoder {vo_params/1e6:.2f}M params)")
for p in sorted(root.rglob("*")):
    if p.is_file() and "__pycache__" not in str(p) and p.suffix in (".safetensors", ".md", ".json"): print(f"  {p.relative_to(root)}  {p.stat().st_size/1e6:.2f} MB")
