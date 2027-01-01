"""
  RADE V3 (experimental) streaming transmitter and receiver.

  There is one OFDM symbol per 40 ms frame, so unlike V2 there is no odd/even frame alignment
  to resolve.  The carriers are 27.8 Hz apart, so the cyclic prefix can only measure the
  frequency offset modulo 27.8 Hz.  The remaining integer number of carriers k is found by a
  small network, see radae/align_v3.py, that keeps running in sync so can correct a wrong choice.
"""

import numpy as np
import torch
from radae.limiter import bpf_taps, StreamingFIR, StreamingLimiter


class RADEv3Transmitter:
    """Encodes 4 feature vectors (40 ms) per call to one OFDM symbol, 320 complex samples at 8 kHz."""

    N_EOO = 4         # end of over symbols
    EOO_GAIN = 1.25   # peak level of the end of over symbols at the input of the limiter

    def __init__(self, model):
        self.model = model
        self.limiter = StreamingLimiter(model.w, model.Fs, model.tx_clip) if model.tx_clip else None
        self.ssb = StreamingFIR(model.ssb_h) if model.ssb_h is not None else None
        # samples of delay through the filters
        self.delay = (self.limiter.delay if self.limiter else 0) + (50 if self.ssb else 0)
        model.core_encoder_statefull.module.apply(lambda m: m.reset() if hasattr(m, 'reset') else None)

    def _filter(self, tx):
        if self.limiter:
            tx = self.limiter(tx)
        return self.ssb(tx) if self.ssb else tx

    def transmit_frame(self, features):
        """features: torch tensor (1,4,21), the last one is the auxiliary BPSK symbol"""
        m = self.model
        with torch.no_grad():
            z = m.core_encoder_statefull(features)[0, 0]
            tx = torch.matmul(torch.complex(z[::2], z[1::2])[None, :], m.Winv)[0].numpy()
        return self._filter(np.concatenate([tx[-m.Ncp:], tx]))

    def eoo(self):
        """End of over sequence, plus enough zeros to flush the filters"""
        m = self.model
        p = m.pend.numpy()
        p = np.tile(np.concatenate([p[-m.Ncp:], p]), self.N_EOO)*self.EOO_GAIN
        return self._filter(np.concatenate([p, np.zeros(self.delay, dtype=p.dtype)]).astype(np.complex64))


class Candidate:
    """A possible timing, and what we know about the carriers there"""

    def __init__(self, n_carriers, n_offsets, timing=0., freq=0.):
        self.timing, self.freq = timing, freq
        self.count = 0                         # consecutive symbols with this timing
        self.llr, self.k = 0., 0               # log likelihood ratio of the best carrier offset k
        self.score = np.zeros(n_offsets)       # log likelihood of each carrier offset
        self.power = np.zeros(n_carriers)      # smoothed power of each carrier
        self.n_power = 0                       # number of symbols in the smoothed power
        self.novelty = 1.                      # 0 if this symbol is the same as the last one
        self.power_novel = np.zeros(n_carriers)     # as power, but only from symbols that change
        self.n_novel = 0
        self.interference = np.zeros(n_carriers, dtype=bool)
        self.power_interference = 0.           # fraction of the received power
        self.snr_est_dB = -10.


class RADEv3Receiver:
    """Feed nin samples (see self.nin) to process(), returns 4 feature vectors or None."""

    ALPHA = 0.94          # smoothing of cyclic prefix and frame correlations, per symbol
    TSIG = 0.31           # signal detection threshold to sync, noise is below 0.30
    THOLD = 0.24          # and to stay in sync
    NSYNC = 4             # consecutive detections to sync
    NCAND = 5             # timings tested at the same time, there can be several peaks without speech
    TALIGN = 5.0          # log likelihood ratio between the best two carrier offsets to sync
    NLONG = 20            # or sync after this many detections, if the strongest timing also has the best
    TLONG = 2.5           # score by this much.  The scores stay low when the symbols repeat
    ALPHA_ALIGN = 0.95    # forgetting factor of the carrier offset scores
    WMIN = 0.2            # smallest weight of a repeated symbol before we sync
    TREALIGN = 9.0        # log likelihood ratio to change the carrier offset in sync
    FMAX = 90.            # largest freq offset (Hz)
    NNEW = 25             # symbols with a stronger correlation at another timing before we resync
    TNEW = 1.35           # how much stronger, the signal has a sidelobe of 0.6 at -88 samples
    HANGOVER = 38         # symbols without a signal before we lose sync, 1.5 s
    TEOO = [[0, 6], [0.48, 0.65]]   # end of over threshold against SNR (dB), false alarms need more margin at high SNR
    ALPHA_EOO = 0.5
    KP, KI = 0.004, 8E-6  # timing loop, slow so it averages over the paths of fading channels
    PPM_MAX = 250
    BETA_F = 0.95         # freq offset tracking
    AGC_TC = 0.1          # AGC time constant (s)
    P_TARGET = 0.5        # AGC target power
    CP_COMBINE_SNR = 2.0  # average the cyclic prefix when the SNR estimate is below this
    TINT = 20.            # a carrier this much stronger than the median has interference on it, more than fading does
    TINT1 = 200.          # add this over the number of symbols we have looked at
    NINT = 0.8            # only look for interference in symbols at least this different from the last

    def __init__(self, model, bpf=True, agc=True, eoo=True, cp_combine=True, verbose=False):
        assert model.align is not None, "no carrier alignment network, run train_align_v3.py"
        self.model = model
        self.M, self.Ncp, self.Fs = model.M, model.Ncp, model.Fs
        self.L = self.M + self.Ncp
        self.df = self.Fs/self.M
        self.agc, self.eoo_en, self.cp_combine, self.verbose = agc, eoo, cp_combine, verbose
        w = model.w.numpy()*self.Fs/(2*np.pi)
        # wide enough for mistuned signals
        self.B = float(w[-1] - w[0]) + 2*self.FMAX
        self.fir = StreamingFIR(bpf_taps(101, self.Fs, self.B, float(w[-1] + w[0])/2)) if bpf else None
        pend = np.fft.fft(model.pend.numpy())
        self.active = np.abs(pend) > 1e-3*np.max(np.abs(pend))
        assert np.sum(self.active) == model.Nc
        self.pend_f = pend[self.active]
        self.W_align = model.align.dft_matrix(model)
        self.power = 0.
        self.nin = self.L
        self.s = 0
        self.n_acq = 0
        self.n_rx = 0         # samples received
        self.pos = 0          # start of the last symbol decoded
        self.buf = np.zeros(3*self.L + self.Ncp, dtype=np.complex64)
        model.core_decoder_statefull.module.reset()
        self._idle()

    def _idle(self):
        self.state = "idle"
        self.count = self.count_new = 0
        self.holdoff = 0
        self.R = np.zeros(self.L, dtype=np.complex64)
        self.P = np.zeros(self.L, dtype=np.float32)
        self.candidates = []
        self.c = self._candidate()
        self.Ry_max = 0.
        self.eoo_metric = 0.
        self.count_eoo = 0
        self.freq_offset = self.delta_hat = self.delta_rate = 0.
        self.phase = 1. + 0j

    @property
    def snr_est_dB(self):
        return self.c.snr_est_dB

    def _candidate(self, timing=0., freq=0.):
        K = self.model.align.kmax
        return Candidate(self.model.Nc + 2*K, 2*K + 1, timing, freq)

    def _correlate(self):
        """Smoothed cyclic prefix correlation at each possible symbol start.  The smoothed power
        is the denominator, so strong symbols count for more on fading channels."""
        L, M, Ncp, a = self.L, self.M, self.Ncp, self.ALPHA
        x = self.buf[L:]
        y1, y2 = x[:L + Ncp - 1], x[M:M + L + Ncp - 1]
        ones = np.ones(Ncp)
        R = np.convolve(y1*np.conj(y2), ones, 'valid')
        P = 0.5*np.convolve(np.abs(y1)**2 + np.abs(y2)**2, ones, 'valid')
        self.R = a*self.R + (1 - a)*R
        self.P = a*self.P + (1 - a)*P

        # an interfering sine wave adds the same correlation to every timing, so remove the median
        R = self.R - (np.median(self.R.real) + 1j*np.median(self.R.imag))
        rho = np.abs(R)/(self.P + 1e-12)
        self.Rm, self.rho = R, rho
        self.g = self.g_max = int(np.argmax(rho))
        self.Ry_max = float(rho[self.g])
        self.sig = self.Ry_max > self.TSIG
        if self.state == "sync":
            # track the peak close to the current timing, sidelobes have a biased freq offset
            n = (int(round(self.delta_hat)) + np.arange(-self.Ncp, self.Ncp + 1)) % L
            g = int(n[np.argmax(rho[n])])
            self.new = self.sig and self.Ry_max > self.TNEW*rho[g]
            self.sig = bool(rho[g] > self.THOLD)
            self.g, self.Ry_max = g, float(rho[g])
            # at the current timing rather than the peak, as the peak can move without speech, and
            # the cyclic prefix is only a copy of the end of the symbol at the correct timing
            self.f_frac = self._freq(int(round(self.delta_hat)) % L)

    def _freq(self, timing):
        """Freq offset from the cyclic prefix, modulo the carrier spacing"""
        return -np.angle(self.Rm[timing])*self.Fs/(2*np.pi*self.M)

    def _peaks(self):
        """The largest peaks of the cyclic prefix correlation, at least Ncp samples apart"""
        rho, g = self.rho.copy(), []
        while len(g) < self.NCAND and np.max(rho) > self.TSIG:
            g.append(int(np.argmax(rho)))
            rho[(g[-1] + np.arange(-self.Ncp, self.Ncp + 1)) % self.L] = 0.
        return g

    def _acquire(self):
        """Update the candidates, and return the best if it's good enough to sync"""
        self.candidates = self._update(self._peaks())
        # the candidates are in order of correlation, so the first has the strongest
        rest = max([c.llr for c in self.candidates[1:]], default=0.)
        if self.candidates and self.candidates[0].count >= self.NLONG and self.candidates[0].llr > rest + self.TLONG:
            return self.candidates[0]
        good = [c for c in self.candidates if c.count >= self.NSYNC and c.llr > self.TALIGN]
        return max(good, key=lambda c: c.llr) if good else None

    def _update(self, timings):
        """Returns candidates for these timings, that continue the existing ones if they are close"""
        L, candidates = self.L, []
        for g in timings:
            # the scores are for one timing
            near = [c for c in self.candidates if c not in candidates and abs((g - c.timing + L/2) % L - L/2) <= self.Ncp]
            c = max(near, key=lambda c: c.count) if near else self._candidate(freq=self._freq(g))
            c.timing = float(g)
            c.count += 1
            # unwrap, so that k means the same thing from one symbol to the next
            c.freq += (self._freq(g) - c.freq + self.df/2) % self.df - self.df/2
            self._align(c, g, c.freq)
            candidates.append(c)
        return candidates

    def _measure(self, c, X0, X1, freq):
        """Update what we know about candidate c from the carriers of the last two symbols"""
        K, a = self.model.align.kmax, self.ALPHA
        P = np.abs(X1)**2
        c.power = p = a*c.power + (1 - a)*P
        c.n_power += 1
        # noise from the unused carriers either side, the median ignores an interfering carrier.
        # Allow for the slope of the input filter
        n = np.r_[0:K, len(P) - K:len(P)]
        noise = np.median(p[n]/self._filter_gain(n - K, freq)) + 1e-12

        # Without speech the symbols are almost the same, so each one tells us little that is new.
        # Compare the coherence of two symbols with that of identical symbols and this much noise.
        # Limit the strongest carriers, they may be interference
        if c.n_power > 1:
            P0, P1 = np.abs(X0[K:-K])**2 + 1e-12, P[K:-K] + 1e-12
            w = np.minimum(1., 9*np.median(P1)/np.maximum(P0, P1))
            same = np.sum(w*np.maximum(0., P1 - noise/(1 - a**c.n_power)))**2
            c.novelty = 1. - min(1., np.abs(np.sum(w*np.conj(X0[K:-K])*X1[K:-K]))**2/max(same, 0.1*np.sum(w*P0)*np.sum(w*P1)))

            # a repeated symbol also has carriers much stronger than the others, so only look for
            # interference when the symbols change
            if c.novelty > self.NINT:
                c.power_novel = a*c.power_novel + (1 - a)*P
                c.n_novel += 1
                q = c.power_novel
                c.interference = q > (self.TINT + self.TINT1/c.n_novel)*np.median(q[K:-K])
                c.power_interference = np.sum(q[c.interference])/np.sum(q)

        # SNR in a 3 kHz noise bandwidth
        good = ~c.interference[K:-K]
        signal = max(np.sum(p[K:-K][good]) - np.sum(good)*noise, 0.01*noise)*self.model.Nc/np.sum(good)
        c.snr_est_dB = 10*np.log10(signal*self.Fs/(noise*self.M*3000))

    def _filter_gain(self, carrier, freq):
        """Power gain of the input filter"""
        if self.fir is None:
            return 1.
        w = self.model.w.numpy()[0] + 2*np.pi*(carrier*self.df + freq)/self.Fs
        h = self.fir.h
        return np.abs(np.exp(-1j*np.outer(w, np.arange(len(h)))) @ h)**2

    def _align(self, c, timing, freq):
        """Update the scores of each integer carrier offset from freq, using the last two symbols"""
        L, M, K = self.L, self.M, self.model.align.kmax
        st = int(round(timing))
        x = self.buf[st:st + 2*L]*np.exp(-2j*np.pi*freq/self.Fs*np.arange(2*L))
        n0 = self.Ncp + self.model.time_offset
        x = np.stack([x[n0:n0 + M], x[L + n0:L + n0 + M]]).astype(np.complex64)
        with torch.no_grad():
            X = torch.matmul(torch.from_numpy(x), self.W_align)
            self._measure(c, X[0].numpy(), X[1].numpy(), freq)
            X[:, torch.from_numpy(c.interference)] = 0.
            score = torch.log_softmax(self.model.align(X[0], X[1]), dim=-1).numpy()
        # in sync we also only forget when there is something new
        weight = c.novelty if c is self.c else max(self.WMIN, c.novelty)
        forget = (1 - self.ALPHA_ALIGN)*(c.novelty if c is self.c else 1.)
        c.score = (1 - forget)*c.score + weight*score
        k = np.arange(-K, K + 1)
        s = np.where(np.abs(freq + k*self.df) <= self.FMAX, c.score, -np.inf)
        i = int(np.argmax(s))
        c.k, c.llr = int(k[i]), float(s[i] - np.max(np.delete(s, i)))

    def process(self, rx):
        assert len(rx) == self.nin
        L, n = self.L, len(rx)
        rx = np.asarray(rx, dtype=np.complex64)
        if self.fir:
            rx = self.fir(rx)
        if self.agc:
            a = np.exp(-n/(self.AGC_TC*self.Fs))
            p = float(np.mean(np.abs(rx)**2))
            # fast attack, so the first strong symbols don't dominate the smoothed correlations
            self.power = max(p, a*self.power + (1 - a)*p)
            rx = rx*np.sqrt(self.P_TARGET/(self.power + 1e-12))
        self.buf = np.concatenate([self.buf[n:], rx])
        self.nin = L
        self.s += 1
        self.n_rx += n
        self._correlate()

        if self.state == "idle":
            self.holdoff = max(0, self.holdoff - 1)
            if not self.sig or self.holdoff:
                self.candidates = []
                return None
            c = self._acquire()
            if c:
                self.state = "sync"
                self.n_acq += 1
                self.delta_hat = c.timing
                self.freq_offset = c.freq + c.k*self.df
                if self.verbose:
                    print(f"{self.s:5d} sync  timing {c.timing:3.0f} freq {self.freq_offset:6.1f} Hz llr {c.llr:4.1f} SNR {c.snr_est_dB:4.1f} dB")
                # the powers are for another freq offset
                self.c = self._candidate()
                self.c.score = np.roll(c.score, -c.k)
                self.candidates = []
            return None

        # timing: proportional + integral loop, the integrator is frozen in fades
        # Without speech the peak of the correlation can be in the wrong place, so give it less weight
        err = (self.g - self.delta_hat + L/2) % L - L/2
        err *= self.c.novelty
        if self.sig:
            self.delta_rate = np.clip(self.delta_rate + self.KI*err, -self.PPM_MAX*1E-6*L, self.PPM_MAX*1E-6*L)
            self.delta_hat += self.KP*err
        self.delta_hat += self.delta_rate
        # freq: the measurement is modulo the carrier spacing
        ferr = (self.f_frac - self.freq_offset + self.df/2) % self.df - self.df/2
        if self.sig:
            self.freq_offset += (1 - self.BETA_F)*self.c.novelty*ferr

        self._align(self.c, self.delta_hat, self.freq_offset)
        k = self.c.k
        if self.sig:
            if k != 0 and self.c.llr > self.TREALIGN:
                self.freq_offset += k*self.df
                self.c = self._candidate()
                if self.verbose:
                    print(f"{self.s:5d} moved {k:d} carriers, freq {self.freq_offset:6.1f} Hz")

        features = self._decode()

        # a stronger signal at another timing.  Without speech there are peaks at the wrong timing, so
        # it must also look more like a V3 signal than this one
        self.candidates = self._update([self.g_max]) if self.new else []
        self.count_new = self.count_new + 1 if self.new else 0
        better = self.new and self.candidates[0].llr > max(self.TALIGN, self.c.llr)
        # leaky, so an isolated noise peak doesn't keep us in sync after the signal has gone
        self.count = max(0, self.count - 4) if self.sig else self.count + 1
        reason = ""
        self.count_eoo = self.count_eoo + 1 if self.eoo_metric > np.interp(self.snr_est_dB, *self.TEOO) else 0
        if self.eoo_en and self.count_eoo == 2:
            reason = "end of over"
        elif self.count >= self.HANGOVER:
            reason = "signal lost"
        elif self.count_new >= self.NNEW and better:
            reason = "new signal"
        if reason:
            if self.verbose:
                print(f"{self.s:5d} idle  {reason}")
            self._idle()
            if reason == "end of over":
                # don't sync on the remaining end of over symbols
                self.holdoff = 2*RADEv3Transmitter.N_EOO
                return None
            return features

        # keep the symbol away from the ends of the buffer by adjusting the next block size
        shift = L//4
        if self.delta_hat > 3*L//4:
            self._shift(shift)
        elif self.delta_hat < L//4:
            self._shift(-shift)
        return features

    def _shift(self, n):
        self.nin = self.L + n
        self.delta_hat -= n
        self.R, self.P = np.roll(self.R, -n), np.roll(self.P, -n)
        for c in self.candidates:
            c.timing = (c.timing - n) % self.L

    def _decode(self):
        L, M, Ncp, m = self.L, self.M, self.Ncp, self.model
        st = L + int(round(self.delta_hat))
        w = 2*np.pi*self.freq_offset/self.Fs
        # the phase of the local oscillator is continuous over blocks of any length
        pos = self.n_rx - len(self.buf) + st
        self.phase *= np.exp(-1j*w*(pos - self.pos))
        self.phase /= abs(self.phase)
        self.pos = pos
        rx = self.buf[st:st + L]*self.phase*np.exp(-1j*w*np.arange(L))
        rx = torch.from_numpy(rx.astype(np.complex64))

        K = self.model.align.kmax
        interference = self.c.interference[K:-K]

        # end of over: the channel measured from a known symbol is sparse in time
        y = np.fft.fft(rx[Ncp:].numpy())
        H = np.zeros(M, dtype=np.complex64)
        H[self.active] = np.where(interference, 0., y[self.active]/self.pend_f)
        h = np.abs(np.fft.ifft(H))**2
        metric = (np.sum(h[:Ncp]) + np.sum(h[-Ncp:]))/(np.sum(h) + 1e-12)
        self.eoo_metric = self.ALPHA_EOO*self.eoo_metric + (1 - self.ALPHA_EOO)*float(metric)

        with torch.no_grad():
            m.cp_combine = self.cp_combine and self.snr_est_dB < self.CP_COMBINE_SNR
            # the sub-sample part of the timing is corrected in the freq domain, otherwise each
            # one sample step would rotate the phase of the carriers by about 70 degrees
            m.correct_time_offset = m.time_offset - (self.delta_hat - round(self.delta_hat))
            self.z_hat = m.demodulate(rx[None, :])
            if np.any(interference):
                # like a notch in the channel, and undo the effect of the interference on the AGC
                self.z_hat *= torch.from_numpy(np.repeat(~interference, 2)).float()
                self.z_hat /= max(0.05, 1. - self.c.power_interference)**0.5
            features = m.core_decoder_statefull(self.z_hat)[0]
        return features.numpy()
