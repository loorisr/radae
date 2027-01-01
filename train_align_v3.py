"""
  Train the carrier alignment network for a RADE V3 model, and store it in the model file.
  Takes less than a minute on a CPU.

  python3 train_align_v3.py features.npy v3/model.pth
"""

import argparse
import math
import numpy as np
import torch
from radae.align_v3 import CarrierAlignNet
from radae.channel import HFChannel
from radae.model_v3 import load_model

parser = argparse.ArgumentParser()
parser.add_argument('features', type=str, help='.npy from prepare_features_v3.py')
parser.add_argument('model', type=str, help='V3 model.pth, updated in place')
parser.add_argument('--steps', type=int, default=2000)
parser.add_argument('--batches', type=int, default=4, help='batches of 64 x 25 s of simulated signal')
parser.add_argument('--snr', type=float, nargs=2, default=[-6, 15])
parser.add_argument('--freq_jitter', type=float, default=2.5, help='std deviation of extra freq offset errors (Hz)')
parser.add_argument('--seed', type=int, default=0)
args = parser.parse_args()

torch.manual_seed(args.seed)
rng = np.random.default_rng(args.seed)
model = load_model(args.model)
M, Ncp, L, Fs = model.M, model.Ncp, model.M + model.Ncp, model.Fs
net = CarrierAlignNet(model.Nc)
K = net.kmax
W = net.dft_matrix(model)
T = 8       # symbols per training example
data = np.load(args.features, mmap_mode='r')

def features(n, length):
    st = rng.integers(0, len(data) - length, n)
    x = torch.tensor(np.stack([data[s:s + length] for s in st]), dtype=torch.float32)
    return torch.cat([x, torch.sign(torch.rand(n, 1, 1) - 0.5).expand(n, length, 1)], dim=2)

def carriers(x):
    """Correct the freq offset measured by the cyclic prefix over T symbols, then demodulate"""
    n = x.shape[1]//L//T
    x = x[:, :n*T*L].reshape(-1, T*L)
    s = x.reshape(-1, T, L)
    f = -torch.angle(torch.sum(s[:, :, :Ncp]*torch.conj(s[:, :, M:]), dim=(1, 2)))*Fs/(2*math.pi*M)
    # the measurement is less accurate with fast fading
    f = f + args.freq_jitter*torch.randn(len(f))
    x = x*torch.exp(-2j*math.pi*f[:, None]*torch.arange(T*L)/Fs)
    return torch.matmul(x.reshape(-1, T, L)[:, :, Ncp + model.time_offset:Ncp + model.time_offset + M], W)

def simulate(chan, n_batches, snr, wrong_timing=False, random_sine=False):
    y = []
    for _ in range(n_batches):
        tx = model.modulate(model.core_encoder(features(64, 2560)))
        tx = tx/torch.sqrt(torch.mean(torch.abs(tx)**2))
        rx = HFChannel(Fs, chan, timing_jitter=0.001, foff_max=0.)(tx, snr(64))
        if random_sine:
            # interfering carrier on 20% of sequences
            amp = (torch.rand(64) < 0.2)*(0.2 + 0.5*torch.rand(64))
            freq = Fs*model.w[0]/(2*math.pi) + 800*torch.rand(64) - 20
            rx = rx + amp[:, None]*torch.exp(2j*math.pi*freq[:, None]*torch.arange(rx.shape[1])/Fs)
        if wrong_timing:
            # half of them on the sidelobe of the cyclic prefix correlation, 88 samples early
            n = 88 + rng.integers(-10, 10) if rng.random() < 0.5 else rng.integers(40, L - 40)
            rx = rx[:, L - n:]
        y.append(carriers(rx))
    return torch.cat(y)

def score(y):
    return torch.sum(net(y[:, :-1], y[:, 1:]), dim=1)

with torch.no_grad():
    y = simulate("random", args.batches, lambda n: args.snr[0] + (args.snr[1] - args.snr[0])*torch.rand(n), random_sine=True)
    noise = carriers(torch.randn(64, 500*L, dtype=torch.complex64))
    noise = torch.cat([noise, simulate("random", args.batches, lambda n: 20*torch.rand(n), wrong_timing=True, random_sine=True)])
opt = torch.optim.Adam(net.parameters(), 2e-3)
sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, args.steps)
right = torch.full((96,), K)
for step in range(args.steps):
    b = y[torch.randint(0, len(y), (96,))]*torch.exp(2j*math.pi*torch.rand(96, 1, 1))
    c = noise[torch.randint(0, len(noise), (64,))]
    # no preference on noise or with the wrong timing, this rejects false acquisitions
    loss = torch.nn.functional.cross_entropy(score(b), right) - 0.2*torch.mean(torch.log_softmax(score(c), dim=1))
    opt.zero_grad()
    loss.backward()
    opt.step()
    sched.step()
print(f"final loss {loss.item():.3f}")

with torch.no_grad():
    llr = lambda s: torch.diff(torch.topk(s, 2, dim=1).values.flip(1), dim=1)
    w = llr(score(simulate("awgn", 1, lambda n: torch.full((n,), 20.), wrong_timing=True)))
    print(f"log likelihood ratio, 99% of wrong timings less than {float(torch.quantile(w, 0.99)):.1f}, ", end="")
    w = llr(score(simulate("awgn", 1, lambda n: torch.full((n,), -4.))))
    print(f"90% of AWGN -4 dB more than {float(torch.quantile(w, 0.1)):.1f}")
    for chan, snr in (("awgn", -4.), ("mpp", -1.), ("mpd", 3.)):
        s = score(simulate(chan, 1, lambda n: torch.full((n,), snr)))
        e8 = float(torch.mean((torch.argmax(s, dim=1) != K).float()))
        s = s[:len(s)//2*2].reshape(-1, 2, 2*K + 1).sum(dim=1)
        print(f"{chan} {snr:4.1f} dB: wrong carrier {100*e8:.1f}% after {T} symbols, {100*float(torch.mean((torch.argmax(s, dim=1) != K).float())):.1f}% after {2*T}")
checkpoint = torch.load(args.model, map_location="cpu", weights_only=True)
checkpoint['align_state_dict'] = {k: v.half() for k, v in net.state_dict().items()}
torch.save(checkpoint, args.model)
