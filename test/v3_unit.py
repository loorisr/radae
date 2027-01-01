"""
  Unit tests for the RADE V3 waveform, peak limiter, HF channel and streaming DSP.  CPU only, a few seconds.
"""

import os, sys
import numpy as np
import torch
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..'))
from radae.channel import HFChannel, doppler
from radae.limiter import StreamingLimiter, limiter_taps, peak_limiter, combine_cp
from radae.model_v3 import RADEV3

torch.manual_seed(1)
fail = 0

def check(name, value, lo, hi):
    global fail
    ok = lo <= value <= hi
    fail += not ok
    print(f"{'ok  ' if ok else 'FAIL'} {name}: {value:.3f} ({lo} .. {hi})")

def err_dB(a, b):
    """error after removing one complex gain per sequence"""
    g = torch.sum(a*torch.conj(b), dim=1, keepdim=True)/torch.sum(torch.abs(b)**2, dim=1, keepdim=True)
    return float(10*torch.log10(torch.mean(torch.abs(a - g*b)**2)/torch.mean(torch.abs(a)**2)))

def symbols(z):
    return torch.complex(z[:, :, ::2], z[:, :, 1::2]).flatten(1)

model = RADEV3()
check("carriers", model.Nc, 28, 28)
check("symbols per frame", model.Ns, 1, 1)
check("samples per frame", model.M + model.Ncp, 320, 320)

# loopback, each impairment the cyclic prefix should absorb
z = 3.*torch.randn(8, 50, 56)
model.tx_clip = 0
quiet = dict(foff_max=0., gain_dB=(0., 0.), timing_jitter=0.)
tx = model.modulate(z)
pnr = torch.full((8,), 200.)
y = symbols(model.demodulate(HFChannel(8000, "awgn", **quiet)(tx, pnr)))
check("loopback error (dB)", err_dB(y, symbols(z)), -200, -35)
model.cp_combine = True
y = symbols(model.demodulate(HFChannel(8000, "awgn", **quiet)(tx, pnr)))
check("loopback error with CP averaging (dB)", err_dB(y, symbols(z)), -200, -35)

# noise: Es/No of the demodulated symbols against theory, with and without CP averaging
power = float(torch.mean(torch.abs(tx)**2))
noise = HFChannel(8000, "awgn", **quiet)
pnr = 20.   # high enough for a precise measurement with this many symbols
theory = 10*np.log10(power*(model.M/8000)/model.Nc*3000) + pnr
for cp, gain in ((False, 0.), (True, 10*np.log10(288/(256 + 16)))):
    model.cp_combine = cp
    y = symbols(model.demodulate(noise(tx, torch.full((8,), pnr))))
    esno = 10*np.log10(10**(-err_dB(y, symbols(z))/10) - 1)
    check(f"Es/No - theory, CP averaging {cp} (dB)", esno - theory, gain - 0.25, gain + 0.25)
model.cp_combine = False

# channel statistics
g = doppler(torch.full((3000,), 1.), 8000, 8000)
check("fading mean power", float(torch.mean(torch.abs(g)**2)), 0.94, 1.06)
r = float(torch.abs(torch.mean(g[:, 4000]*torch.conj(g[:, 0]))))
check("fading autocorrelation at 0.5 s, 1 Hz Doppler", r, 0.24, 0.34)   # exp(-2(pi 0.5 0.5)^2) = 0.29
x = torch.zeros(1, 8000, dtype=torch.complex64)
x[0, 4000] = 1.
h = torch.abs(HFChannel(8000, "mpd", centre=True, **quiet)(x, torch.tensor([200.]))[0])
t = torch.nonzero(h > 0.3*torch.max(h)).flatten()
check("MPD delay spread (samples)", float(t[-1] - t[0]), 32, 32)

# limiter, the first symbol differs as peak_limiter() truncates the start of the filter's output
tx = tx/torch.sqrt(torch.mean(torch.abs(tx)**2))
papr = lambda x: float(10*torch.log10(torch.quantile(torch.abs(x)**2, 0.999)/torch.mean(torch.abs(x)**2)))
lim = peak_limiter(tx, limiter_taps(model.w, 8000), 1.4)
check("PAPR reduction (dB)", papr(tx) - papr(lim), 2.5, 9)
s = StreamingLimiter(model.w, 8000, 1.4)
out = np.concatenate([s(b) for b in tx[0].numpy().reshape(-1, 320)])
check("streaming limiter error (dB)", 10*np.log10(np.mean(np.abs(out[s.delay:] - lim[0, :-s.delay].numpy())[320:]**2)/np.mean(np.abs(out)**2)), -300, -80)

print("FAIL" if fail else "PASS")
