"""
  Compare RADE models: loss versus SNR (or peak power to noise ratio) over simulated HF channels.

  Genie tests: the frequency offset is small and the timing is centred between the paths.  Use
  rx3.py to test the complete receiver.

  python3 evaluate_v3.py dev.npy 250725/checkpoints/checkpoint_epoch_200.pth v3_model/model.pth
"""

import argparse
import numpy as np
import torch
from radae import distortion_loss
from radae.model_v3 import load_model
from radae.channel import HFChannel

parser = argparse.ArgumentParser()
parser.add_argument('features', type=str, help='test features from prepare_features_v3.py, or 36 element .f32 features from lpcnet_demo')
parser.add_argument('models', type=str, nargs='+', help='V3 model.pth files, or a V2 checkpoint')
parser.add_argument('--channels', type=str, nargs='+', default=['awgn', 'mpp', 'mpd'])
parser.add_argument('--snr', type=float, nargs='+', default=[-8, -6, -4, -2, 0, 3, 6, 12, 20], help='SNRs in dB, 3 kHz noise bandwidth')
parser.add_argument('--peak', action='store_true', help='--snr is the ratio of peak power to noise, i.e. compare models at the same transmitter peak power')
parser.add_argument('--n', type=int, default=256, help='number of 10 second sequences (default 256)')
parser.add_argument('--cp_combine', action='store_true', help='average the cyclic prefix in the receiver')
parser.add_argument('--tx_clip', type=float, default=None, help='override the clip level of the models, 0 to disable')
parser.add_argument('--seed', type=int, default=0)
args = parser.parse_args()

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
if args.features.endswith('.npy'):
    features = np.load(args.features, mmap_mode='r')
else:
    features = np.fromfile(args.features, dtype=np.float32).reshape(-1, 36)[:, :20]
seq, skip = 1000, 100
rng = np.random.default_rng(args.seed)
st = rng.integers(0, features.shape[0] - seq, args.n)
f = torch.tensor(np.stack([features[s:s + seq] for s in st]), dtype=torch.float32, device=device)
aux = torch.tensor(rng.choice([-1., 1.], (args.n, seq//4)), dtype=torch.float32, device=device).repeat_interleave(4, dim=1)
f = torch.cat([f, aux[:, :, None]], dim=2)

print(f"{'model':28s} {'chan':5s} PAPR  " + " ".join(f"{s:6.0f}" for s in args.snr))
for fn in args.models:
    model = load_model(fn, device)
    model.cp_combine = args.cp_combine
    if args.tx_clip is not None:
        model.tx_clip = args.tx_clip
    for chan in args.channels:
        res = []
        for snr in args.snr:
            tot, pk, av = [], [], []
            for i in range(0, args.n, 64):
                g = torch.Generator(device=device).manual_seed(1000*args.seed + i)
                channel = HFChannel(model.Fs, chan, timing_jitter=0.00025, foff_max=0.5, gain_dB=(0., 0.), generator=g)
                with torch.no_grad():
                    torch.manual_seed(i)
                    z = model.core_encoder(f[i:i + 64])
                    tx = model.modulate(z)
                    peak, power = torch.amax(torch.abs(tx)**2, dim=1), torch.mean(torch.abs(tx)**2)
                    ref = torch.quantile(peak, 0.95) if args.peak else power
                    rx = channel(tx, torch.full((tx.shape[0],), snr, device=device) - 10*torch.log10(ref))
                    f_hat = model.core_decoder(model.demodulate(rx))
                    tot.append(distortion_loss(f[i:i + 64, skip:, :20], f_hat[:, skip:, :20]))
                    pk.append(peak); av.append(power)
            res.append(float(torch.mean(torch.cat(tot))))
        papr = 10*np.log10(float(torch.quantile(torch.cat(pk), 0.95)/torch.mean(torch.stack(av))))
        print(f"{fn[-28:]:28s} {chan:5s} {papr:4.1f}  " + " ".join(f"{r:6.3f}" for r in res), flush=True)
