"""
  Prepare RADE V3 training features from a tree of speech files (.flac or .wav, 16 kHz).

  Runs lpcnet_demo in parallel over chunks of speech, and writes the 20 features used by RADE
  in a compact float16 .npy file, about 14 Mbyte per hour of speech.  A random gain is applied
  to each file so the model sees a range of speech levels.

  python3 prepare_features_v3.py ~/.cache/LibriSpeech/LibriSpeech/train-clean-100 train.npy
"""

import argparse, os, subprocess, sys, tempfile
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import numpy as np
import soundfile as sf

parser = argparse.ArgumentParser()
parser.add_argument('speech_dir', type=str, help='directory searched for .flac and .wav files')
parser.add_argument('features', type=str, help='output file of features in .npy format')
parser.add_argument('--lpcnet_demo', type=str, default='build/src/lpcnet_demo', help='path to lpcnet_demo')
parser.add_argument('--chunk', type=float, default=600, help='process speech in chunks of about this many seconds (default 600)')
parser.add_argument('--gain_dB', type=float, nargs=2, default=[-12, 6], help='random gain range (default -12 6)')
parser.add_argument('--jobs', type=int, default=max(1, (os.cpu_count() or 2) - 4), help='number of parallel jobs')
args = parser.parse_args()

files = sorted(p for p in Path(args.speech_dir).rglob('*') if p.suffix in ('.flac', '.wav'))
np.random.default_rng(1).shuffle(files)
print(f"{len(files)} files", file=sys.stderr)

# group files into chunks
chunks, chunk, secs = [], [], 0.
for p in files:
    info = sf.info(p)
    if info.samplerate != 16000 or info.channels != 1:
        sys.exit(f"{p}: need 16 kHz mono")
    chunk.append(p)
    secs += info.duration
    if secs > args.chunk:
        chunks.append(chunk)
        chunk, secs = [], 0.
if chunk:
    chunks.append(chunk)

def extract(i):
    rng = np.random.default_rng(i)
    x = []
    for p in chunks[i]:
        s, _ = sf.read(p, dtype='float32')
        g = 10**(rng.uniform(*args.gain_dB)/20)
        x.append(s*min(g, 0.99/(np.max(np.abs(s)) + 1e-9)))
    with tempfile.TemporaryDirectory() as d:
        (np.concatenate(x)*32767).astype(np.int16).tofile(f"{d}/in.s16")
        subprocess.run([args.lpcnet_demo, '-features', f"{d}/in.s16", f"{d}/out.f32"], check=True, stderr=subprocess.DEVNULL)
        return np.fromfile(f"{d}/out.f32", dtype=np.float32).reshape(-1, 36)[:, :20].astype(np.float16)

with ThreadPoolExecutor(args.jobs) as ex:
    features = np.concatenate(list(ex.map(extract, range(len(chunks)))))
assert np.all(np.isfinite(features))
np.save(args.features, features)
print(f"{args.features}: {features.shape[0]/360000:.1f} hours", file=sys.stderr)
