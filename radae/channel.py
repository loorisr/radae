"""
  HF channel simulation for training and testing, rate Fs, runs on the GPU.

  Each sequence in a batch gets its own channel: two path Watterson model with random
  delay and Doppler spread, fine timing and frequency offset, gain, and noise.  As it
  works in the time domain at rate Fs the effects that grow with the OFDM symbol length
  are modelled: inter carrier interference from Doppler and frequency offsets, and inter
  symbol interference when the delay spread exceeds the cyclic prefix.  No Octave and no
  fading files required.
"""

import math as m
import torch

# name: (Doppler spread Hz, path delay s), None is AWGN
CHANNELS = {"awgn": None, "mpg": (0.1, 0.0005), "mpp": (1.0, 0.002), "mpd": (2.0, 0.004)}


def fast_len(n):
    """Smallest FFT length >= n with no prime factors above 5"""
    while True:
        r = n
        for p in (2, 3, 5):
            while r % p == 0:
                r //= p
        if r == 1:
            return n
        n += 1


def doppler(fd, n, Fs, generator=None, fs_low=50):
    """Fading samples, shape (batch,n), unit mean power, Gaussian Doppler power spectrum
    with 2 sigma width fd (Hz, one per sequence)."""
    dev = fd.device
    n_low = n*fs_low//Fs + 2
    N = max(1024, 2*n_low)
    f = torch.fft.fftfreq(N, 1/fs_low, device=dev)[None, :]
    sigma = fd[:, None]/2
    H = torch.exp(-f**2/(4*sigma**2))
    H = H/torch.sqrt(torch.sum(H**2, dim=1, keepdim=True))
    x = torch.randn((len(fd), N), dtype=torch.complex64, device=dev, generator=generator)
    g = torch.fft.ifft(x*H, norm="forward")[:, :n_low]
    # linear interpolation to rate Fs
    t = torch.arange(n, device=dev)*(fs_low/Fs)
    i = t.long()
    a = t - i
    return g[:, i]*(1 - a) + g[:, i + 1]*a


class HFChannel:
    """Applies a random (training) or fixed (test) HF channel to a batch of rate Fs signals.

    chan: "random" for training, or one of CHANNELS.  The noise level is set by pnr3k_dB, the
    ratio of a unit amplitude carrier to the noise power in 3 kHz, so a model is rewarded for
    the average power it can deliver from a peak limited transmitter."""

    def __init__(self, Fs=8000, chan="random", p_awgn=0.15, delay_max=0.004, fd_range=(0.1, 2.0),
                 timing_jitter=0.0005, foff_max=1.5, gain_dB=(-4., 2.), centre=True, generator=None):
        self.Fs = Fs
        self.chan = chan
        self.p_awgn = p_awgn
        self.delay_max = delay_max
        self.fd_range = fd_range
        self.timing_jitter = timing_jitter
        self.foff_max = foff_max
        self.gain_dB = gain_dB
        self.centre = centre
        self.generator = generator

    def __call__(self, tx, pnr3k_dB):
        B, n = tx.shape
        dev = tx.device
        rand = lambda: torch.rand(B, device=dev, generator=self.generator)
        random = self.chan == "random"

        if random:
            d = self.delay_max*rand()
            lo, hi = m.log(self.fd_range[0]), m.log(self.fd_range[1])
            fd = torch.exp(lo + (hi - lo)*rand())
            awgn = rand() < self.p_awgn
        else:
            awgn = torch.full((B,), CHANNELS[self.chan] is None, device=dev)
            fd_, d_ = CHANNELS[self.chan] or (0.1, 0.)
            fd = torch.full((B,), fd_, device=dev)
            d = torch.full((B,), d_, device=dev)
        d = torch.where(awgn, 0., d)

        g1 = doppler(fd, n, self.Fs, self.generator)*(0.5**0.5)
        g2 = doppler(fd, n, self.Fs, self.generator)*(0.5**0.5)
        g1 = torch.where(awgn[:, None], 1. + 0j, g1)
        g2 = torch.where(awgn[:, None], 0. + 0j, g2)

        # The timing estimator locks somewhere between the two paths, usually close to the
        # stronger one
        u = 0.5*torch.ones(B, device=dev) if self.centre and not random else rand()
        tau1 = -u*d + self.timing_jitter*(2*rand() - 1)

        # fractional delays in the freq domain, zero padded so nothing wraps around
        pad = int(0.02*self.Fs)
        N = fast_len(n + 2*pad)
        X = torch.fft.fft(torch.nn.functional.pad(tx, (pad, N - n - pad)))
        w = 2*m.pi*torch.fft.fftfreq(N, 1/self.Fs, device=dev)[None, :]
        p1 = torch.fft.ifft(X*torch.exp(-1j*w*tau1[:, None]))[:, pad:pad + n]
        p2 = torch.fft.ifft(X*torch.exp(-1j*w*(tau1 + d)[:, None]))[:, pad:pad + n]
        rx = g1*p1 + g2*p2

        foff = self.foff_max*(2*rand() - 1)
        t = torch.arange(n, device=dev)/self.Fs
        rx = rx*torch.exp(1j*2*m.pi*(rand()[:, None] + foff[:, None]*t))

        No = 10**(-pnr3k_dB/10)/3000
        rx = rx + torch.sqrt(No*self.Fs)[:, None]*torch.randn(rx.shape, dtype=rx.dtype, device=dev, generator=self.generator)

        lo, hi = self.gain_dB
        return rx*10**((lo + (hi - lo)*rand())/20)[:, None]
