"""
  RADE V3 (experimental) transmitter: features in, rate Fs complex samples out.

  lpcnet_demo -features speech.s16 features_in.f32
  python3 tx3.py v3/model.pth features_in.f32 tx.c64
"""

import argparse, sys
import numpy as np
import torch
from radae.model_v3 import load_model
from radae_v3 import RADEv3Transmitter

parser = argparse.ArgumentParser()
parser.add_argument('model', type=str, help='path to V3 model.pth')
parser.add_argument('features', type=str, help='input features, 36 element .f32 from lpcnet_demo')
parser.add_argument('tx', type=str, help='output rate Fs=8000 Hz samples in ..IQIQ.. .f32 format, peak level about 1.0')
parser.add_argument('--no_eoo', action='store_false', dest='eoo', help='disable the end of over sequence')
parser.add_argument('--aux', type=float, default=-1., help='value of the auxiliary BPSK symbol (default -1)')
args = parser.parse_args()

tx = RADEv3Transmitter(load_model(args.model))
f = np.fromfile(args.features, dtype=np.float32).reshape(-1, 36)[:, :20]
f = np.concatenate([f, np.full((len(f), 1), args.aux, dtype=np.float32)], axis=1)
out = [tx.transmit_frame(torch.from_numpy(f[i:i + 4])[None]) for i in range(0, len(f) - 3, 4)]
if args.eoo:
    out.append(tx.eoo())
out = np.concatenate(out)
out.astype(np.complex64).tofile(args.tx)
power = np.abs(out)**2
print(f"{len(out)/8000:.1f} s  peak {np.max(power)**0.5:.2f}  PAPR {10*np.log10(np.max(power)/np.mean(power)):.2f} dB", file=sys.stderr)
