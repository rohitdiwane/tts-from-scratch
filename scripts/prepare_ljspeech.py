"""STEP 1. Prepare LJSpeech for the aligner (MFA).

MFA wants a folder where every utterance has two files with the same name:
    LJ001-0001.wav   (audio)      LJ001-0001.lab   (its text)
We write the .lab files and symlink the .wav files next to them.
"""
import argparse, csv, json, os, pathlib, re
from tqdm import tqdm


def clean_text(s):
    s = s.replace("’", "'").replace("“", '"').replace("”", '"')
    return re.sub(r"\s+", " ", s).strip()


parser = argparse.ArgumentParser()
parser.add_argument("--dataset", required=True, help="folder containing metadata.csv and wavs/")
parser.add_argument("--out", required=True)
args = parser.parse_args()

dataset = pathlib.Path(args.dataset).resolve()
corpus = pathlib.Path(args.out) / "mfa" / "corpus"
corpus.mkdir(parents=True, exist_ok=True)

# metadata.csv lines look like:  id|raw text|normalized text   (we use the normalized one)
with open(dataset / "metadata.csv", encoding="utf-8") as f:
    rows = [(r[0], clean_text(r[2])) for r in csv.reader(f, delimiter="|", quoting=csv.QUOTE_NONE) if len(r) >= 3]

manifest = []
for utt_id, text in tqdm(rows):
    wav = dataset / "wavs" / f"{utt_id}.wav"
    link = corpus / f"{utt_id}.wav"
    if not (link.exists() or link.is_symlink()):
        os.symlink(wav, link)
    (corpus / f"{utt_id}.lab").write_text(text.lower(), encoding="utf-8")
    manifest.append({"id": utt_id, "text": text, "wav": str(wav)})

(pathlib.Path(args.out) / "manifest.json").write_text(json.dumps(manifest, indent=2))
print(f"Prepared {len(manifest)} utterances in {corpus}")
