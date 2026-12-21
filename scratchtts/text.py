"""Text -> phoneme tokens.

A phoneme is a basic speech sound ("HH", "AH", "L", "OW" for "hello").
The model never sees letters, only phoneme ids. "sil" means silence/pause.
"""
import re

# Special ids. Real phonemes get ids starting at 4.
PAD, BOS, EOS, UNK = 0, 1, 2, 3      # padding, begin-of-utterance, end-of-utterance, unknown
SIL = "sil"                          # pause token

_PAUSE_PUNCTUATION = set(',;:.!?-()"')
_g2p = None                          # grapheme-to-phoneme model, loaded on first use


def _get_g2p():
    global _g2p
    if _g2p is None:
        from g2p_en import G2p       # needs NLTK data downloaded once (see README)
        _g2p = G2p()
    return _g2p


def normalize_mfa_label(label):
    """Turn an aligner phone label into our token: stress digits removed, silences -> 'sil'."""
    label = label.strip()
    if label == "" or label.lower() in ("sil", "sp"):
        return SIL
    if label.lower() == "spn":       # aligner's "spoken noise / unknown word"
        return "spn"
    return re.sub(r"[0-2]$", "", label.upper())      # AH0 -> AH


def text_to_phonemes(text):
    """'Hello, world.' -> 'sil HH AH L OW sil W ER L D sil'

    Punctuation becomes a pause, and we always start and end with silence,
    because the aligner's training data looks like that.
    """
    raw = _get_g2p()(re.sub(r"\s+", " ", text.strip()))
    tokens = [SIL]
    for item in raw:
        item = str(item)
        if re.fullmatch(r"[A-Z]+[0-2]?", item):                    # a phoneme like "AH0"
            tokens.append(re.sub(r"[0-2]$", "", item))
        elif item in _PAUSE_PUNCTUATION and tokens[-1] != SIL:     # a pause (never two in a row)
            tokens.append(SIL)
    if tokens[-1] != SIL:
        tokens.append(SIL)
    return " ".join(tokens)


def build_vocab(phoneme_strings):
    """Give every phoneme seen in the data an integer id."""
    phonemes = sorted(set(" ".join(phoneme_strings).split()))
    vocab = {"<pad>": PAD, "<bos>": BOS, "<eos>": EOS, "<unk>": UNK}
    for i, p in enumerate(phonemes):
        vocab[p] = i + 4
    return vocab


def encode_phonemes(phoneme_string, vocab):
    """'sil HH AH' -> [BOS, id(sil), id(HH), id(AH), EOS]"""
    return [BOS] + [vocab.get(p, UNK) for p in phoneme_string.split()] + [EOS]
