"""
  Carrier alignment network for RADE V3.

  The carriers are 27.8 Hz apart, so the cyclic prefix measures the frequency offset modulo
  27.8 Hz.  This small network finds the remaining integer number of carriers.  It looks at the
  28 carriers of two adjacent symbols at each candidate offset, and returns a score that is
  largest when they look like symbols from the V3 encoder.  The scores of successive symbols are
  log likelihoods, so can be added.  Like the V2 frame sync network it is trained after the
  encoder, see train_align_v3.py.
"""

import math
import torch
from torch import nn

ALIGN_KMAX = 3    # candidates are -KMAX..KMAX carriers


class CarrierAlignNet(nn.Module):
    def __init__(self, Nc, kmax=ALIGN_KMAX):
        super().__init__()
        self.Nc = Nc
        self.kmax = kmax
        self.net = nn.Sequential(nn.Linear(4*Nc, 128), nn.ReLU(), nn.Linear(128, 64), nn.ReLU(), nn.Linear(64, 1))

    def dft_matrix(self, model):
        """(M, Nc+2*kmax) DFT matrix for the carriers and their neighbours"""
        c0 = int(round(float(model.w[0])*model.M/(2*math.pi)))
        carriers = torch.arange(c0 - self.kmax, c0 + self.Nc + self.kmax)
        return torch.exp(-2j*math.pi*torch.outer(torch.arange(model.M), carriers)/model.M)

    def forward(self, prev, this):
        """prev, this: complex (..., Nc+2*kmax) carriers of adjacent symbols.  Returns (..., 2*kmax+1)"""
        x = []
        for k in range(2*self.kmax + 1):
            a = torch.cat([prev[..., k:k + self.Nc], this[..., k:k + self.Nc]], dim=-1)
            a = a/(torch.sqrt(torch.mean(torch.abs(a)**2, dim=-1, keepdim=True)) + 1e-9)
            x.append(torch.cat([a.real, a.imag], dim=-1))
        # adjacent symbol pairs overlap, hence the 0.5
        return 0.5*self.net(torch.stack(x, dim=-2))[..., 0]
