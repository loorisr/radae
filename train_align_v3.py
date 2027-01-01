"""
  Train the carrier alignment network for a RADE V3 model, and store it in the model file.
  Takes about two minutes on a CPU.

  Without speech the encoder sends almost the same symbol again and again, and the cyclic prefix
  correlation has peaks at several timings.  So some of the training features are background noise.

  python3 train_align_v3.py features.npy v3/model.pth
"""

import argparse
import math
import subprocess
import tempfile
import numpy as np
import torch
from radae.align_v3 import CarrierAlignNet
from radae.channel import HFChannel
from radae.model_v3 import load_model

parser = argparse.ArgumentParser()
parser.add_argument('features', type=str, help='.npy from prepare_features_v3.py')
parser.add_argument('model', type=str, help='V3 model.pth, updated in place')
parser.add_argument('--steps', type=int, default=5000)
parser.add_argument('--batches', type=int, default=8, help='batches of 64 x 25 s of simulated signal')
parser.add_argument('--snr', type=float, nargs=2, default=[-6, 15])
parser.add_argument('--freq_jitter', type=float, default=2.5, help='std deviation of extra freq offset errors (Hz)')
parser.add_argument('--silence', type=float, default=0.4, help='fraction of the training signal without speech')
parser.add_argument('--lpcnet_demo', type=str, default='build/src/lpcnet_demo', help='path to lpcnet_demo')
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

def background(n, secs=10):
    """Features of n different background noises, from digital silence to -40 dBFS"""
    x = []
    for i in range(n):
        N = secs*16000
        X = np.fft.rfft(rng.standard_normal(N))*(np.arange(N//2 + 1)/N + 0.005)**rng.uniform(-1.5, 0.3)
        y = np.fft.irfft(X)
        y = y*10**(rng.uniform(-90, -40)/20)/np.std(y)
        if rng.random() < 0.3:
            # mains hum
            y = y + 10**(rng.uniform(-80, -45)/20)*np.sin(2*np.pi*rng.choice([50, 60, 100, 120])*np.arange(N)/16000)
        x.append(y if i else 0*y)
    with tempfile.TemporaryDirectory() as d:
        np.round(np.concatenate(x)*32767).astype(np.int16).tofile(f"{d}/in.s16")
        subprocess.run([args.lpcnet_demo, '-features', f"{d}/in.s16", f"{d}/out.f32"], check=True, stderr=subprocess.DEVNULL)
        x = np.fromfile(f"{d}/out.f32", dtype=np.float32).reshape(-1, 36)[:, :20]
    # without the transitions between noises
    return [x[i*secs*100 + 50:(i + 1)*secs*100 - 50] for i in range(n)]

def features(n, length, silence):
    st = rng.integers(0, len(data) - length, n)
    x = np.stack([data[s:s + length] for s in st]).astype(np.float32)
    for i in range(n):
        # replace 1 to 8 s sections of speech, always with the same background noise
        b, t = backgrounds[rng.integers(len(backgrounds))], 0
        while t < length:
            d = min(int(rng.integers(100, 800)), length - t)
            if rng.random() < silence:
                s = rng.integers(0, len(b) - d + 1)
                x[i, t:t + d] = b[s:s + d]
            t += d
    x = torch.from_numpy(x)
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

def simulate(chan, n_batches, snr, wrong_timing=False, random_sine=False, silence=args.silence):
    y = []
    for _ in range(n_batches):
        tx = model.modulate(model.core_encoder(features(64, 2560, silence)))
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

backgrounds = background(100)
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
    for silence in (0., 1.):
        w = llr(score(simulate("awgn", 1, lambda n: torch.full((n,), 20.), wrong_timing=True, silence=silence)))
        print(f"{'silence' if silence else 'speech'}: log likelihood ratio, 99% of wrong timings less than {float(torch.quantile(w, 0.99)):.1f}, ", end="")
        w = llr(score(simulate("awgn", 1, lambda n: torch.full((n,), -4.), silence=silence)))
        print(f"90% of AWGN -4 dB more than {float(torch.quantile(w, 0.1)):.1f}")
    for chan, snr, silence in (("awgn", -4., 0.), ("mpp", -1., 0.), ("mpd", 3., 0.), ("awgn", -4., 1.), ("mpp", -1., 1.), ("mpd", 3., 1.)):
        s = score(simulate(chan, 1, lambda n: torch.full((n,), snr), silence=silence))
        e8 = float(torch.mean((torch.argmax(s, dim=1) != K).float()))
        s = s[:len(s)//2*2].reshape(-1, 2, 2*K + 1).sum(dim=1)
        print(f"{chan} {snr:4.1f} dB {'silence' if silence else 'speech'}: wrong carrier {100*e8:.1f}% after {T} symbols, {100*float(torch.mean((torch.argmax(s, dim=1) != K).float())):.1f}% after {2*T}")
checkpoint = torch.load(args.model, map_location="cpu", weights_only=True)
checkpoint['align_state_dict'] = {k: v.half() for k, v in net.state_dict().items()}
torch.save(checkpoint, args.model)
