# tts-from-scratch

A small, readable text-to-speech (TTS) system **trained entirely from random initialization** on
[LJSpeech](https://keithito.com/LJ-Speech-Dataset/): one English speaker, about 24 hours of audio.
No pretrained TTS, acoustic, vocoder or language-model weights are used anywhere.

It is a research and teaching baseline, built to be read: each file is short, commented, and the
whole pipeline runs from one dataset download to a speech file. It is not a state-of-the-art system.

```
text --> phonemes --> ScratchTTS (duration + acoustic model) --> mel spectrogram --> neural vocoder --> .wav
```

## Training flow

![How tts-from-scratch is trained: data preparation, acoustic model, neural vocoder, synthesis](docs/images/training_flow.png)

The acoustic model (step 2) and the vocoder (step 3) are trained separately and only meet at synthesis (step 4).

| Part | What it is | Size |
|---|---|---|
| Acoustic model | Conv encoder, duration predictor, length regulator, conv decoder (mel, pitch, voicing) | 3.13M params |
| Vocoder (optional) | HiFi-GAN-style generator trained with 8 discriminators | 3.56M params (generator) |
| Aligner (training labels only) | Montreal Forced Aligner gives phone durations; not used at inference | external |

New here? Read [`docs/HOW_IT_WORKS.md`](docs/HOW_IT_WORKS.md) first (5 minutes).

## Results

Acoustic model on the held-out test split (328 utterances), trained 250 epochs in about an hour on one
NVIDIA A10G (batch 64, AdamW, learning rate 5e-4):

| Metric | Value |
|---|---|
| Mel L1 (teacher-forced, log-mel) | 0.694 |
| Duration error | 1.69 frames per phoneme (about 20 ms) |
| Free-running length ratio (1.0 = natural pace) | 0.96 |

Mel L1 is an acoustic reconstruction error, **not** a quality score. No MOS, UTMOS or WER is reported,
and no comparison with other systems is claimed. Listen to the output; judge it yourself.

What to expect to hear:
* With **Griffin-Lim** (the default, no extra training): intelligible but buzzy and robotic.
* With the **neural vocoder**: the buzz is largely replaced by a normal voiced sound.
* Intonation stays flat in both cases (see [Limitations](#limitations)).

## Quick start

Requires Python 3.10+, PyTorch with CUDA for training (CPU is enough for the tests), and about
30 GB of disk for the dataset and features.

```bash
git clone https://github.com/rohitdiwane/tts-from-scratch.git && cd tts-from-scratch
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
python -c "import nltk; [nltk.download(x) for x in ('averaged_perceptron_tagger_eng','cmudict')]"

export PYTHONPATH=.
python tests/smoke_test.py          # whole pipeline on synthetic data, CPU, about a minute
python tests/smoke_test_vocoder.py  # vocoder
python tests/smoke_test_export.py   # Hugging Face export
```
Each test should end with an "ALL OK" or "ok ..." line.

## Full pipeline

All commands run from the repository root with `export PYTHONPATH=.`.

**1. Download LJSpeech** and prepare the folder the aligner needs (writes `.lab` transcripts and
symlinks each `.wav` next to them):
```bash
mkdir -p data && cd data
wget https://data.keithito.com/data/speech/LJSpeech-1.1.tar.bz2 && tar -xjf LJSpeech-1.1.tar.bz2 && cd ..
python scripts/prepare_ljspeech.py --dataset data/LJSpeech-1.1 --out data/processed
```

**2. Align** audio and text with [Montreal Forced Aligner](https://montreal-forced-aligner.readthedocs.io/)
(install it in its own conda environment; it has heavy dependencies):
```bash
conda create -y -n aligner -c conda-forge montreal-forced-aligner && conda activate aligner
mfa model download acoustic english_us_arpa
mfa model download dictionary english_us_arpa
mfa align -j $(nproc) --single_speaker --clean \
  data/processed/mfa/corpus english_us_arpa english_us_arpa data/processed/mfa/aligned
conda deactivate
```
`--single_speaker` matters: without it MFA uses one CPU core for the whole corpus.

**3. Extract features** (mel, pitch, voicing, per-phoneme frame counts). Tokens come straight from the
aligner's phone tier, so phones and durations always agree:
```bash
python scripts/extract_features.py --prepared data/processed \
  --alignments data/processed/mfa/aligned --out data/features
```
The last line reports missing and unusable utterances; both should be about zero.

**4. Train the acoustic model:**
```bash
python scripts/train.py --config configs/base.json          # add --resume runs/acoustic/last.pt to continue
```
Checkpoints and TensorBoard logs go to `runs/acoustic/`. `best.pt` has the lowest validation loss.

**5. Synthesize and evaluate:**
```bash
python scripts/infer.py --checkpoint runs/acoustic/best.pt \
  --text "The quick brown fox jumps over the lazy dog." --output demo.wav
python scripts/evaluate.py --checkpoint runs/acoustic/best.pt \
  --manifest data/features/manifest.jsonl --out runs/acoustic/eval
```
Write numbers as words ("nineteen ninety nine"); digits are read unreliably.

**6. Optional: train the neural vocoder** (about 200,000 steps, roughly 9 to 12 hours on an A10G; it saves
listenable samples every 5,000 steps, so stop when it sounds good):
```bash
python scripts/train_vocoder.py --config configs/vocoder.json
python scripts/infer.py --checkpoint runs/acoustic/best.pt --vocoder runs/vocoder/generator_0100000.pt \
  --text "Hello, how are you doing today?" --output demo_vocoder.wav
python scripts/plot_vocoder.py --samples runs/vocoder/samples --tb runs/vocoder/tb --out progress.png
```
Details, loss recipe and limits: [`docs/VOCODER.md`](docs/VOCODER.md).

**7. Optional: package for the Hugging Face Hub** (weights only, safetensors, with a generated model card):
```bash
python scripts/export_for_hub.py --acoustic runs/acoustic/best.pt \
  --vocoder runs/vocoder/generator_0100000.pt --eval runs/acoustic/eval/metrics.json \
  --out hub_export --repo-id <your-username>/tts-from-scratch
```

## Repository layout

```
scratchtts/            the library (each file is short and commented)
  text.py             phoneme vocabulary, text -> phoneme ids
  audio.py            wav <-> mel/pitch/voicing, Griffin-Lim
  data.py             dataset and batch padding
  model.py            encoder, duration predictor, length regulator, decoder
  losses.py           duration, mel, pitch and voicing losses
  vocoder.py          generator, discriminators, GAN losses, GPU mel spectrogram
  hub.py              load exported safetensors models
scripts/              one script per pipeline step
  prepare_ljspeech.py  extract_features.py  train.py  infer.py  evaluate.py
  train_vocoder.py     plot_vocoder.py      export_for_hub.py  infer_hub.py
configs/              base.json (acoustic model), vocoder.json
tests/                CPU smoke tests on synthetic data
docs/                 HOW_IT_WORKS.md, VOCODER.md, QUALITY_TRACK.md, EXPERIMENTS.md
```

## Limitations

* **English only, one speaker.** This is not a voice-cloning system.
* **Flat, robotic intonation.** The acoustic model regresses mel spectrograms with an L1 loss, which averages
  over many plausible pitch contours. Fixing this needs a stronger acoustic model (pitch and energy
  conditioning, or a generative model), not a better vocoder.
* **Vocoder mismatch.** The vocoder is trained on mels of real audio, while the acoustic model produces smoother
  mels, so output can sound a little dull. Fine-tuning the vocoder on predicted mels is the standard fix and is
  not implemented here.
* **Text handling.** Pronunciations come from g2p-en. Numbers, abbreviations and rare words are often wrong.
* **Alignments are labels, not ground truth.** Inspect them if durations look odd.

## Responsible use

The training data is the voice of a real person (a LibriVox volunteer reader). Label generated audio as
synthetic and do not present it as a recording of a real person or use it to deceive.

## Scope and claims

This is an independent research baseline. It is not a reproduction of any proprietary system, and no metric
parity with any other system is claimed. Experiment ideas and the details to record for each run are in
[`docs/EXPERIMENTS.md`](docs/EXPERIMENTS.md).

## Acknowledgements

* [LJSpeech](https://keithito.com/LJ-Speech-Dataset/) by Keith Ito and Linda Johnson (public domain).
* [Montreal Forced Aligner](https://montreal-forced-aligner.readthedocs.io/) for phone durations.
* [g2p-en](https://github.com/Kyubyong/g2p) for grapheme-to-phoneme conversion.
* Vocoder design follows HiFi-GAN: Kong, Kim and Bae, *HiFi-GAN: Generative Adversarial Networks for
  Efficient and High Fidelity Speech Synthesis*, NeurIPS 2020.

## License

Apache-2.0. See [`LICENSE`](LICENSE). The dataset and the tools listed above have their own licenses.
