"""
  RADE V3 (experimental) model.

  Same core encoder/decoder as V2, with:

  1. 40 ms OFDM symbols, one symbol per 40 ms frame.  The cyclic prefix is still 4 ms but is
     now 10% rather than 20% of the symbol, which is power and bandwidth returned to speech.
  2. Trained at rate Fs over random channels, 0..4 ms delay and 0.1..2 Hz Doppler, rather than
     a single MPP channel, see channel.py.
  3. Peak limiter (clip and filter) in the transmitter and in the training loop.
"""

import torch
from .radae import RADAE
from . import dsp
from .align_v3 import CarrierAlignNet
from .limiter import limiter_taps, peak_limiter, filter_same, combine_cp

V3_LATENT_DIM = 56
V3_W1_DEC = 128


class RADEV3(RADAE):
    def __init__(self, feature_dim=21, latent_dim=V3_LATENT_DIM, symbol_period=0.04, cyclic_prefix=0.004,
                 tx_clip=1.0, time_offset=-16, cp_combine=False, w1_enc=64, w2_enc=96, w1_dec=V3_W1_DEC, w2_dec=32,
                 ssb_bpf=True):
        super().__init__(feature_dim, latent_dim, EbNodB=100, rate_Fs=True, bottleneck=0, Nzmf=1, peak=True,
                         cyclic_prefix=cyclic_prefix, symbol_period=symbol_period, time_offset=time_offset,
                         correct_time_offset=time_offset, w1_enc=w1_enc, w2_enc=w2_enc, w1_dec=w1_dec, w2_dec=w2_dec,
                         w1_dec_stateful=w1_dec)
        self.tx_clip = tx_clip
        self.cp_combine = cp_combine
        self.limiter_h = limiter_taps(self.w, self.Fs)
        # end of over symbol, quadratic phases for a low PAPR, as the transmitter is peak limited
        k = torch.arange(self.Nc)
        self.pend = torch.matmul(torch.exp(1j*torch.pi*k**2/self.Nc), self.Winv)
        self.pend = self.pend/torch.amax(torch.abs(self.pend))
        # 300-2700 Hz SSB transmit filter
        self.ssb_h = None
        if ssb_bpf:
            bpf = dsp.complex_bpf(101, self.Fs, 2400, 1500, 0)
            self.ssb_h = torch.tensor(bpf.h, dtype=torch.complex64)*torch.exp(1j*bpf.alpha*(torch.arange(101) - 50))

    def modulate(self, z):
        """Latents (batch,frames,latent_dim) to rate Fs transmit signal (batch,samples)"""
        B = z.shape[0]
        tx_sym = torch.reshape(z[:, :, ::2] + 1j*z[:, :, 1::2], (B, -1, self.Nc))
        tx = torch.matmul(tx_sym, self.Winv)
        tx = torch.reshape(torch.cat([tx[:, :, -self.Ncp:], tx], dim=2), (B, -1))
        if self.tx_clip:
            tx = peak_limiter(tx, self.limiter_h, self.tx_clip)
        if self.ssb_h is not None:
            tx = filter_same(tx, self.ssb_h)
        return tx

    def demodulate(self, rx):
        """Rate Fs received signal (batch,samples), freq and timing corrected, to latents"""
        B = rx.shape[0]
        rx = torch.reshape(rx, (B, -1, self.M + self.Ncp))
        if self.cp_combine:
            rx = combine_cp(rx, self.M, self.Ncp, self.time_offset)
        n0 = self.Ncp + self.time_offset
        rx_sym = torch.matmul(rx[:, :, n0:n0 + self.M], self.Wfwd)
        rx_sym = rx_sym*torch.exp(-1j*self.correct_time_offset*self.w)
        rx_sym = torch.reshape(rx_sym, (B, -1, self.latent_dim//2))
        return torch.stack([rx_sym.real, rx_sym.imag], dim=-1).flatten(-2)

    def forward(self, features, channel, pnr3k_dB):
        z = self.core_encoder(features)
        tx = self.modulate(z)
        rx = channel(tx, pnr3k_dB)
        z_hat = self.demodulate(rx)
        mag2 = torch.abs(tx)**2
        return {"features_hat": self.core_decoder(z_hat), "z": z, "z_hat": z_hat, "tx": tx,
                "peak_power": torch.amax(mag2, dim=1), "av_power": torch.mean(mag2, dim=1)}


def load_model(filename, device="cpu"):
    """Load a V3 model, or a V2 checkpoint (V2 has no peak limiter, and like rx2.py prefers
    the phase reference 8 samples after the start of the DFT window)."""
    ck = torch.load(filename, map_location='cpu', weights_only=True)
    if isinstance(ck.get('model_args'), dict):
        model = RADEV3(**ck['model_args'])
    else:
        model = RADEV3(symbol_period=0.02, tx_clip=0)
        model.correct_time_offset = -8
    sd = {k: v.float() if v.is_floating_point() else v for k, v in ck['state_dict'].items() if k.startswith(('core_encoder.', 'core_decoder.'))}
    missing, unexpected = model.load_state_dict(sd, strict=False)
    assert not unexpected and all('statefull' in k for k in missing), (missing, unexpected)
    model.core_encoder_statefull_load_state_dict()
    model.core_decoder_statefull_load_state_dict()
    model.align = None
    if 'align_state_dict' in ck:
        model.align = CarrierAlignNet(model.Nc)
        model.align.load_state_dict({k: v.float() for k, v in ck['align_state_dict'].items()})
    model.to(device)
    model.move_device(device)
    model.eval()
    return model
