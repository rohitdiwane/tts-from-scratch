> The recipe below is implemented in `docs/VOCODER.md` (mel L1 + feature matching + least-squares
> GAN loss; the multi-resolution STFT loss was left out to keep the code small).

# Quality track: replace Griffin-Lim with a neural vocoder trained from zero

The first baseline intentionally uses Griffin-Lim so the acoustic model can be
validated without importing any pretrained neural weights. For substantially better
audio, train a compact HiFi-GAN-style vocoder from random initialization.

Recommended second-stage plan:
1. Freeze the trained acoustic model and synthesize/retain aligned ground-truth mel
   spectrograms from LJSpeech.
2. Train a generator G(mel)->waveform and multi-period + multi-scale discriminators
   from random initialization.
3. Use multi-resolution STFT loss, mel reconstruction loss, feature matching loss,
   and adversarial hinge loss.
4. Keep all generator/discriminator weights random at initialization.
5. Evaluate audio with blinded human MOS and an independent ASR WER.

A standard HiFi-GAN generator is not a tiny model. Start with fewer channels and
upsampling rates matching the mel hop (e.g. [8, 8, 2, 2] for total 256). Use
discriminator updates carefully and monitor for instability. Do not report the
Griffin-Lim baseline as equivalent to a neural-vocoder system.
