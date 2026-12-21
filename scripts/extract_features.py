"""STEP 3. Turn audio + aligner output into training data.

For every utterance we save:
    tokens     phoneme ids taken from the aligner's phone list (silences included)
    durations  how many audio frames each phoneme lasts (sums to the number of frames)
    mel, f0, voiced   the acoustic features (see scratchtts/audio.py)
"""
import argparse, json, pathlib, random
import numpy as np, torch
from tqdm import tqdm
from scratchtts.audio import load_audio, acoustic_features, SR, HOP
from scratchtts.text import build_vocab, encode_phonemes, normalize_mfa_label


def read_phones(textgrid_path):
    """Read the aligner's phone tier -> list of (start_sec, end_sec, label)."""
    from textgrid import TextGrid
    tiers = TextGrid.fromFile(str(textgrid_path)).tiers
    phone_tier = ([t for t in tiers if "phone" in t.name.lower()] or tiers)[0]
    return [(float(i.minTime), float(i.maxTime), str(i.mark)) for i in phone_tier.intervals]


def frame_durations(phones, n_frames):
    """Convert phone times (seconds) to frame counts, so that:
         * the counts add up exactly to n_frames
         * every phone gets at least 1 frame
    We round the END time of each phone (not its length) so rounding errors never pile up.
    Returns None if the utterance is too short to fit all phones.
    """
    n = len(phones)
    if n == 0 or n_frames < n:
        return None
    ends = [int(round(end * SR / HOP)) for _, end, _ in phones]
    ends[-1] = n_frames                                     # last phone ends with the audio
    for i in range(n - 2, -1, -1):                          # leave room for the phones after
        ends[i] = min(ends[i], ends[i + 1] - 1)
    previous = 0
    for i in range(n):                                      # ...and at least 1 frame each
        ends[i] = max(ends[i], previous + 1)
        previous = ends[i]
    if ends[-1] != n_frames:
        return None
    return np.diff([0] + ends).astype(np.int64)


def find_textgrid(folder, utt_id):
    direct = folder / f"{utt_id}.TextGrid"
    if direct.exists():
        return direct
    nested = list(folder.rglob(f"{utt_id}.TextGrid"))       # MFA sometimes uses speaker subfolders
    return nested[0] if nested else None


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--prepared", required=True, help="output folder of prepare_ljspeech.py")
    parser.add_argument("--alignments", required=True, help="folder with MFA .TextGrid files")
    parser.add_argument("--out", required=True)
    args = parser.parse_args()
    prepared, out = pathlib.Path(args.prepared), pathlib.Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    items = json.loads((prepared / "manifest.json").read_text())

    # Fixed random split by utterance: 95% train, 2.5% valid, 2.5% test.
    ids = [x["id"] for x in items]
    random.Random(1234).shuffle(ids)
    n = len(ids)
    split = {u: "train" if i < int(0.95 * n) else "valid" if i < int(0.975 * n) else "test"
             for i, u in enumerate(ids)}

    # Pass 1: read every alignment, then build the phoneme vocabulary from them.
    aligned, missing = [], 0
    for item in tqdm(items, desc="read alignments"):
        path = find_textgrid(pathlib.Path(args.alignments), item["id"])
        if path is None:
            missing += 1
            continue
        phones = [(s, e, normalize_mfa_label(label)) for s, e, label in read_phones(path)]
        if phones:
            aligned.append((item, phones))
    vocab = build_vocab([" ".join(p[2] for p in phones) for _, phones in aligned])
    (out / "vocab.json").write_text(json.dumps(vocab, indent=2))

    # Pass 2: compute features and durations, save one .pt file per utterance.
    manifest, unusable = [], 0
    for item, phones in tqdm(aligned, desc="extract features"):
        mel, f0, voiced = acoustic_features(load_audio(item["wav"]))
        durations = frame_durations(phones, len(mel))
        if durations is None:
            unusable += 1
            continue
        tokens = encode_phonemes(" ".join(p[2] for p in phones), vocab)       # [BOS, phones..., EOS]
        durations = np.concatenate([[0], durations, [0]])                      # BOS/EOS take no frames
        assert len(tokens) == len(durations) and durations.sum() == len(mel)
        path = out / f"{item['id']}.pt"
        torch.save({"mel": torch.tensor(mel), "f0": torch.tensor(f0), "voiced": torch.tensor(voiced),
                    "durations": torch.tensor(durations)}, path)
        manifest.append({"id": item["id"], "tokens": tokens, "feature": str(path), "split": split[item["id"]]})

    (out / "manifest.jsonl").write_text("".join(json.dumps(m) + "\n" for m in manifest))
    print(f"Wrote {len(manifest)} utterances | missing alignment: {missing} | unusable: {unusable} | vocab: {len(vocab)}")
