"""Audio <-> features.

Features per audio frame (one frame = hop_length = 256 samples = ~11.6 ms):
  * log-mel spectrogram : 80 numbers describing the sound's frequency content
  * log-F0              : pitch (0 where unvoiced)
  * voiced              : 1 if the frame is a pitched sound (vowel), 0 otherwise
"""
import numpy as np
import librosa

SR, N_FFT, HOP, N_MELS, FMIN = 22050, 1024, 256, 80, 40


def load_audio(path, sr=SR):
    y, _ = librosa.load(path, sr=sr, mono=True)
    return y.astype(np.float32)


def acoustic_features(y, sr=SR):
    """Waveform -> (log_mel [T,80], log_f0 [T], voiced [T])"""
    mel = librosa.feature.melspectrogram(y=y, sr=sr, n_fft=N_FFT, hop_length=HOP, win_length=N_FFT,
                                         n_mels=N_MELS, fmin=FMIN, fmax=sr / 2, power=1.0)
    log_mel = np.log(np.maximum(mel, 1e-5)).T.astype(np.float32)          # [T, 80]

    f0 = librosa.yin(y, fmin=60, fmax=500, sr=sr, frame_length=N_FFT, hop_length=HOP)
    loudness = librosa.feature.rms(y=y, frame_length=N_FFT, hop_length=HOP)[0]

    T = min(len(log_mel), len(f0), len(loudness))                         # make lengths agree
    log_mel, f0, loudness = log_mel[:T], f0[:T].astype(np.float32), loudness[:T]

    voiced = ((f0 > 60) & (f0 < 500) & (loudness > 0.008)).astype(np.float32)
    log_f0 = np.log(np.maximum(f0, 1.0)).astype(np.float32)
    log_f0[voiced == 0] = 0.0                                             # no pitch when unvoiced
    return log_mel, log_f0, voiced


def griffin_lim(log_mel, sr=SR, n_iter=64):
    """log-mel [T,80] -> waveform. Griffin-Lim guesses the missing phase iteratively.
    It is simple but sounds buzzy; a trained neural vocoder sounds much better."""
    mel = np.exp(log_mel.T)
    spec = librosa.feature.inverse.mel_to_stft(mel, sr=sr, n_fft=N_FFT, power=1.0,
                                               fmin=FMIN, fmax=sr / 2)
    return librosa.griffinlim(spec, n_iter=n_iter, hop_length=HOP, win_length=N_FFT).astype(np.float32)
