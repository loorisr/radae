"""
  RADE V3 end to end test: transmitter -> HF channel -> receiver, in streaming form.

  python3 test/v3_spot.py v3/model.pth features_in.f32 --chan mpp --snr 0 --freq_offset 30
  python3 test/v3_spot.py v3/model.pth --noise 600       false acquisition test
"""

import argparse, os, sys
import numpy as np
import torch
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..'))
from radae import distortion_loss
from radae.channel import HFChannel
from radae.model_v3 import load_model
from radae_v3 import RADEv3Receiver, RADEv3Transmitter

parser = argparse.ArgumentParser()
parser.add_argument('model', type=str)
parser.add_argument('features', type=str, nargs='?', default='', help='36 element .f32 features from lpcnet_demo')
parser.add_argument('--chan', type=str, default='awgn', help='awgn, mpg, mpp or mpd')
parser.add_argument('--snr', type=float, default=10, help='SNR in a 3 kHz noise bandwidth (dB)')
parser.add_argument('--freq_offset', type=float, default=10.)
parser.add_argument('--ppm', type=float, default=0., help='sample clock offset')
parser.add_argument('--sine_amp', type=float, default=0., help='amplitude of an interfering sine wave')
parser.add_argument('--sine_freq', type=float, default=1000.)
parser.add_argument('--noise', type=float, default=0., help='no signal, test for false acquisition over this many seconds')
parser.add_argument('--start', type=float, default=0., help='start this many seconds into the features')
parser.add_argument('--secs', type=float, default=0., help='length of speech to use (default all)')
parser.add_argument('--silence', type=float, default=0., help='add this many seconds without speech at the start, and again in the middle')
parser.add_argument('--seed', type=int, default=0)
parser.add_argument('--no_cp_combine', action='store_false', dest='cp_combine')
parser.add_argument('--no_eoo', action='store_false', dest='eoo')
parser.add_argument('--loss_test', type=float, default=0., help='PASS if the loss is less than this, with one acquisition')
parser.add_argument('--verbose', action='store_true')
args = parser.parse_args()

torch.manual_seed(args.seed)
model = load_model(args.model)
Fs = model.Fs
pre = int(1.03*Fs) + 37*args.seed % 320

if args.noise:
    tx, power = np.zeros(int(args.noise*Fs), dtype=np.complex64), 0.5
else:
    f = np.fromfile(args.features, dtype=np.float32).reshape(-1, 36)[int(100*args.start):, :20]
    if args.secs:
        f = f[:int(100*args.secs)]
    if args.silence:
        # repeat the quietest frame, c0 is the first feature
        silence = np.tile(f[np.argmin(f[:, 0])], (int(100*args.silence), 1))
        f = np.concatenate([silence, f[:len(f)//2], silence, f[len(f)//2:]])
    f = f[:len(f)//4*4]
    f = np.concatenate([f, -np.ones((len(f), 1), dtype=np.float32)], axis=1)
    transmitter = RADEv3Transmitter(model)
    tx = np.concatenate([transmitter.transmit_frame(torch.from_numpy(f[i:i + 4])[None]) for i in range(0, len(f), 4)])
    power = np.mean(np.abs(tx)**2)
    n_eoo = pre + len(tx)
    tx = np.concatenate([np.zeros(pre), tx, transmitter.eoo(), np.zeros(3*Fs)])
t = np.arange(len(tx))/Fs
tx = tx*np.exp(2j*np.pi*args.freq_offset*t) + args.sine_amp*np.exp(2j*np.pi*args.sine_freq*t)
channel = HFChannel(Fs, args.chan, timing_jitter=0., foff_max=0., gain_dB=(0., 0.))
rx = channel(torch.tensor(tx, dtype=torch.complex64)[None], torch.tensor([args.snr - 10*np.log10(power)]))[0].numpy()
if args.ppm:
    from scipy.signal import resample
    rx = resample(rx, int(round(len(rx)*(1 + args.ppm*1E-6))))

receiver = RADEv3Receiver(model, eoo=args.eoo, cp_combine=args.cp_combine, verbose=args.verbose)
n, out, start, n_end, snr_est = 0, [], None, None, []
while n + receiver.nin <= len(rx):
    nin, state = receiver.nin, receiver.state
    features = receiver.process(rx[n:n + nin])
    n += nin
    # don't score what is decoded from noise after the end of the speech
    if features is not None and (args.noise or n < n_eoo):
        start = n if start is None else start
        out.append(features)
        snr_est.append(receiver.snr_est_dB)
    if state == "sync" and receiver.state == "idle":
        n_end = n
if args.noise:
    print(f"false acquisitions: {receiver.n_acq} in {args.noise:.0f} s")
    print("PASS" if receiver.n_acq == 0 else "FAIL")
    sys.exit(0)
if not out:
    print("no sync")
    print("FAIL")
    sys.exit(0)

# align in time, discard the first and last second
f_hat = np.concatenate(out)
f_hat = torch.from_numpy(f_hat[100:max(200, len(f_hat) - 100)])
f = torch.from_numpy(f)
loss, lag = min((float(distortion_loss(f[None, i:i + len(f_hat), :20], f_hat[None, :, :20])), i) for i in range(len(f) - len(f_hat) + 1))
ber = float(torch.mean((f[lag:lag + len(f_hat), 20]*f_hat[:, 20] < 0).float()))
end = f"{(n_end - n_eoo)/Fs:5.2f}" if n_end else "  -  "
print(f"{args.chan} SNR {args.snr:5.1f} offset {args.freq_offset:5.1f} Hz: loss {loss:.3f} BER {ber:.3f} n_acq {receiver.n_acq} "
      f"acq {(start - pre)/Fs:5.2f} s  stop {end} s after speech  freq {receiver.freq_offset:5.1f}  SNR est {np.mean(snr_est):5.1f} dB")
if args.verbose:
    print("loss each second:", *[f"{float(distortion_loss(f[None, lag + i:lag + i + 100, :20], f_hat[None, i:i + 100, :20])):.2f}" for i in range(0, len(f_hat) - 99, 100)])
if args.loss_test:
    print("PASS" if loss < args.loss_test and receiver.n_acq == 1 else "FAIL")
