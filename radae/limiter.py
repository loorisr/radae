"""
  Peak limiter for OFDM transmit signals, and other small DSP functions shared by V2 and V3.

  The limiter clips the envelope, then filters to remove the energy this creates outside of the
  carriers.  It works across symbol boundaries, as that is where most of the peaks are once the
  signal has passed through an SSB filter: clipping one OFDM symbol at a time is ineffective.
"""

import numpy as np
import torch
from .channel import fast_len

LIMITER_NTAP = 33      # each iteration delays the transmit signal by (NTAP-1)/2 samples
LIMITER_MARGIN = 400   # filter bandwidth in excess of the carriers (Hz)
LIMITER_ITER = 2


def bpf_taps(Ntap, Fs, bandwidth, centre):
    """Linear phase complex band pass FIR filter, Hamming window, unity gain at centre"""
    n = torch.arange(Ntap) - (Ntap - 1)/2
    h = torch.sinc(n*bandwidth/Fs)*torch.hamming_window(Ntap, periodic=False)
    return (h/torch.sum(h))*torch.exp(2j*torch.pi*n*centre/Fs)


def filter_same(x, h):
    """Filter signals (batch,samples) with odd length FIR h, without the filter's delay"""
    n, L = x.shape[1], len(h)
    N = fast_len(n + L)
    X = torch.fft.fft(x, n=N)*torch.fft.fft(h.to(x.device), n=N)
    return torch.fft.ifft(X)[:, (L - 1)//2:(L - 1)//2 + n]


def peak_limiter(x, h, level, n_iter=LIMITER_ITER):
    """Clip the envelope of x to level, then filter to remove the out of band products of the
    clipper.  The filter brings back some of the peak, so iterate."""
    for _ in range(n_iter):
        x = x*torch.clamp(level/(torch.abs(x) + 1e-9), max=1.)
        x = filter_same(x, h)
    return x


def limiter_taps(w, Fs):
    """Limiter filter for carriers at w (rads/sample)"""
    f = w*Fs/(2*torch.pi)
    return bpf_taps(LIMITER_NTAP, Fs, float(f[-1] - f[0]) + LIMITER_MARGIN, float(f[-1] + f[0])/2)


def combine_cp(rx, M, Ncp, time_offset):
    """Average cyclic prefix samples with the part of the symbol they are a copy of.

    rx is (..., Ncp+M), and the DFT window starts at Ncp+time_offset.  Just the samples that
    precede and follow the window are used, each is a copy of a sample inside the window, so
    the signal is unchanged and the noise on these samples is halved."""
    n0 = Ncp + time_offset
    rx = rx.clone()
    head, tail = rx[..., :Ncp].clone(), rx[..., M:M + Ncp].clone()
    av = 0.5*(head + tail)
    rx[..., n0:Ncp] = av[..., n0:Ncp]
    rx[..., M:M + n0] = av[..., :n0]
    return rx


class StreamingFIR:
    """Complex FIR filter that keeps its state between blocks"""

    def __init__(self, h):
        self.h = np.asarray(h, dtype=np.complex64)
        self.mem = np.zeros(len(h) - 1, dtype=np.complex64)

    def __call__(self, x):
        x = np.concatenate([self.mem, x])
        self.mem = x[len(x) - len(self.mem):]
        return np.convolve(x, self.h, mode='valid').astype(np.complex64)


class StreamingLimiter:
    """Streaming version of peak_limiter(), delays the signal by self.delay samples"""

    def __init__(self, w, Fs, level):
        h = limiter_taps(w, Fs)
        self.level = level
        self.firs = [StreamingFIR(h) for _ in range(LIMITER_ITER)]
        self.delay = LIMITER_ITER*(LIMITER_NTAP - 1)//2

    def __call__(self, tx):
        for fir in self.firs:
            tx = fir(tx*np.minimum(1, self.level/(np.abs(tx) + 1e-9)))
        return tx
