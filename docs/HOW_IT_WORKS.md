# How tts-from-scratch works (read this first)

Goal: type text, get speech. We train a small neural network **from random weights** on
LJSpeech (one speaker, ~24 h).

## The idea in one picture

```
"Hello, world."
   | text.py (g2p-en)
   v
phonemes:  sil HH AH L OW sil W ER L D sil        <- the sounds, not the letters
   | model.py: encoder
   v
one vector per phoneme
   | duration predictor: "HH lasts 6 frames, AH 9 frames, ..."   (1 frame = 11.6 ms)
   | length regulator: repeat each vector for its frames
   v
one vector per audio frame
   | decoder
   v
mel spectrogram (80 numbers per frame)  = picture of the sound
   | audio.py: Griffin-Lim
   v
waveform (.wav)
```

## Why we need an aligner (MFA)

To train the duration predictor we must know how long each phoneme really lasts in each
recording. The Montreal Forced Aligner listens to audio + text and outputs those times. It is
used only to make training labels; none of its weights are used by ScratchTTS.

## The five steps (one script each, run in order)

| Step | Script | What it does |
|---|---|---|
| 1 | `scripts/prepare_ljspeech.py` | Makes the folder MFA needs (wav + text side by side) |
| 2 | `mfa align ...` (see README) | Produces a `.TextGrid` of phone start/end times per utterance |
| 3 | `scripts/extract_features.py` | Computes mel/pitch/voicing; turns times into frame counts; saves `.pt` files + `vocab.json` |
| 4 | `scripts/train.py` | Trains the model; saves `runs/.../best.pt` |
| 7 (optional) | `scripts/train_vocoder.py` | Trains a neural vocoder; use it with `infer.py --vocoder` (see `docs/VOCODER.md`) |
| 5 | `scripts/infer.py` | Text -> wav. `scripts/evaluate.py` scores the test split |

## The code, file by file (all short)

* `scratchtts/text.py` : phoneme vocabulary, text -> phoneme ids
* `scratchtts/audio.py` : wav -> mel/pitch/voicing, and mel -> wav (Griffin-Lim)
* `scratchtts/data.py` : loads the saved features, pads utterances into batches
* `scratchtts/model.py` : the network (encoder, duration predictor, length regulator, decoder)
* `scratchtts/losses.py` : the four errors added together (duration, mel, pitch, voicing)

## Things worth knowing

* **Teacher forcing.** In training the decoder is *given* the true durations; at inference it
  uses the predicted ones. That is why `evaluate.py` reports duration error separately.
* **Padding.** Utterances in a batch have different lengths, so shorter ones are padded with
  zeros. The model multiplies by a mask so padding never changes the result.
* **Shapes.** B = batch, N = phonemes, T = frames, C = hidden size. `model.py` lists them.
* **Why it sounds robotic.** The mel loss averages possible outputs (a blurry spectrogram), and
  Griffin-Lim guesses phase. A trained neural vocoder (`QUALITY_TRACK.md`) fixes the second part.
* **Audio settings** (sample rate 22050, hop 256, 80 mels) are constants at the top of
  `scratchtts/audio.py`. The matching keys in the config are only used for the output file.
* **Try it:** `python tests/smoke_test.py` runs every step on synthetic data in about a minute on CPU.
