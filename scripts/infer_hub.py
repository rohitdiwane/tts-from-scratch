"""Text -> speech from an exported (safetensors) ScratchTTS folder.

    python infer_hub.py --text "Hello there." --output out.wav
"""
import argparse, pathlib, sys
import soundfile as sf
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))      # so `import scratchtts` works from the repo root
from scratchtts.hub import synthesize

parser = argparse.ArgumentParser()
parser.add_argument("--text", required=True)
parser.add_argument("--output", required=True)
parser.add_argument("--acoustic", default="acoustic")
parser.add_argument("--vocoder", default="vocoder", help="use 'none' for the buzzy Griffin-Lim fallback")
args = parser.parse_args()

wav, sr = synthesize(args.text, args.acoustic, None if args.vocoder == "none" else args.vocoder)
sf.write(args.output, wav, sr)
print("Saved", args.output)
