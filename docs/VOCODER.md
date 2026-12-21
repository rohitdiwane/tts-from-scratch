# Neural vocoder (replaces Griffin-Lim)

`scratchtts/vocoder.py` + `scripts/train_vocoder.py`. A compact HiFi-GAN-style GAN trained
from random weights on LJSpeech audio. It needs only the wav files, not the aligner or ScratchTTS.

## Why
Griffin-Lim guesses the phase of the waveform, which is the buzzy/robotic sound. A neural
vocoder learns to produce realistic voiced audio from a mel spectrogram.

## How the GAN works (the 30-second version)
* **Generator** (3.6M params): mel [B,80,T] -> waveform [B,1,T*256], by upsampling 8x8x2x2.
* **Discriminators** (8 of them): score audio as real/fake from different views. Five fold the
  waveform by a period (2,3,5,7,11) to catch pitch structure; three look at the raw waveform at
  three time scales.
* **Generator loss** = 45 x mel L1 (generated audio's mel vs the real mel)
  \+ adversarial loss (fool the discriminators) + 2 x feature matching (match their internal features).
* **Discriminator loss** = least-squares GAN (real -> 1, fake -> 0).
* Training clips are random 8192-sample (0.37 s) pieces of the real recordings; the mel is
  computed on the fly on the GPU by `MelSpec`, which matches `audio.py` to ~1e-6.

## Run
```bash
python scripts/train_vocoder.py --config configs/vocoder.json        # needs data/LJSpeech-1.1/wavs
python scripts/train_vocoder.py --config configs/vocoder.json --resume runs/vocoder/last.pt
```
It prints `steps/s` every 100 steps: total hours = max_steps / steps_per_s / 3600
(default 200,000 steps). Every 5,000 steps it saves `runs/vocoder/generator_<step>.pt`, a
validation mel L1, and a listenable `runs/vocoder/samples/step_<step>.wav` next to `real_0.wav`.
Compare them by ear: the GAN usually sounds clearly better well before the loss flattens.

## Use it
```bash
python scripts/infer.py --checkpoint runs/acoustic/best.pt --vocoder runs/vocoder/generator_0200000.pt \
  --text "Hello, how are you doing today?" --output out.wav
```

## Honest limits
* It is trained on mels of REAL audio. ScratchTTS's mels are blurrier, so output can still be a
  little muffled. The standard fix is to fine-tune the vocoder on ScratchTTS's own predicted mels
  (teacher-forced durations); not implemented here.
* It removes the buzz. It does not fix flat, robotic *intonation*, which comes from the
  acoustic model (L1 regression averages possible pitches). Better prosody needs a stronger
  acoustic model (pitch/energy conditioning, or a generative model).
* Discriminators are larger (17.7M) than the generator, as is normal for GANs. Early losses are
  noisy; judge by the validation mel L1 and by listening, not by `adv` or `disc`.
* Verified here only on synthetic audio on CPU (`tests/smoke_test_vocoder.py`); real speed and
  quality will come from your A10G run.
