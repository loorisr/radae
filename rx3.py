"""
  RADE V3 (experimental) receiver: rate Fs complex samples in, features out.

  python3 rx3.py v3/model.pth rx.c64 features_out.f32
  lpcnet_demo -fargan-synthesis features_out.f32 speech_out.s16
"""

import argparse, sys
import numpy as np
from radae.model_v3 import load_model
from radae_v3 import RADEv3Receiver

parser = argparse.ArgumentParser()
parser.add_argument('model', type=str, help='path to V3 model.pth')
parser.add_argument('rx', type=str, help='input rate Fs=8000 Hz samples in ..IQIQ.. .f32 format')
parser.add_argument('features', type=str, help='output features, 36 element .f32 for lpcnet_demo')
parser.add_argument('--no_eoo', action='store_false', dest='eoo', help='disable end of over detection')
parser.add_argument('--no_cp_combine', action='store_false', dest='cp_combine', help='never average the cyclic prefix')
parser.add_argument('--no_limit_pitch', action='store_false', dest='limit_pitch', help='disable limit on pitch feature, used to prevent pops')
parser.add_argument('--quiet', action='store_false', dest='verbose', help='no state changes')
args = parser.parse_args()

rx = np.fromfile(args.rx, dtype=np.complex64)
receiver = RADEv3Receiver(load_model(args.model), eoo=args.eoo, cp_combine=args.cp_combine, verbose=args.verbose)
n, out = 0, []
while n + receiver.nin <= len(rx):
    nin = receiver.nin
    f = receiver.process(rx[n:n + nin])
    n += nin
    if f is not None:
        out.append(f)
out = np.concatenate(out) if out else np.zeros((0, 21), dtype=np.float32)
if args.limit_pitch:
    out[:, 18] = np.maximum(out[:, 18], -1.4)
features = np.zeros((len(out), 36), dtype=np.float32)
features[:, :20] = out[:, :20]
features.tofile(args.features)
print(f"n_acq: {receiver.n_acq}  decoded: {len(out)/100:.1f} s", file=sys.stderr)
