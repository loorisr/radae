"""
  Train a RADE V3 model.  See README_v3.md.

  Features are held on the GPU, and the HF channel is simulated there, so there are no channel
  files to generate and no data loader.

  python3 train_v3.py train.npy v3_model --steps 72000 --batch-size 512
"""

import argparse, json, os, sys, time
import numpy as np
import torch
from radae import distortion_loss
from radae.model_v3 import RADEV3
from radae.channel import HFChannel

parser = argparse.ArgumentParser()
parser.add_argument('features', type=str, help='training features from prepare_features_v3.py')
parser.add_argument('output', type=str, help='path to output folder')
parser.add_argument('--symbol_period', type=float, default=0.04, help='OFDM symbol period including cyclic prefix in seconds (default 0.04, V2 is 0.02)')
parser.add_argument('--latent_dim', type=int, default=56, help='latent dimension, twice the number of QAM symbols per 40 ms frame (default 56)')
parser.add_argument('--w1_dec', type=int, default=128, help='decoder GRU output dimension (default 128)')
parser.add_argument('--tx_clip', type=float, default=1.0, help='clip level for the peak limiter, 0 to disable (default 1.0)')
parser.add_argument('--pnr', type=float, nargs=2, default=[-3, 20], help='peak power to noise ratio range in dB, 3 kHz noise bandwidth (default -3 20)')
parser.add_argument('--steps', type=int, default=72000, help='number of training steps (default 72000)')
parser.add_argument('--batch-size', type=int, default=512)
parser.add_argument('--sequence-length', type=int, default=400, help='feature vectors per sequence (default 400, 4 seconds)')
parser.add_argument('--lr', type=float, default=0.003, help='peak learning rate (default 0.003)')
parser.add_argument('--initial-checkpoint', type=str, default="", help='start from the weights of this model, V2 or V3')
parser.add_argument('--save_every', type=int, default=2000, help='save a checkpoint every this many steps')
parser.add_argument('--seed', type=int, default=1)
args = parser.parse_args()

torch.manual_seed(args.seed)
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
os.makedirs(args.output, exist_ok=True)

features = torch.from_numpy(np.load(args.features)).to(device)
print(f"{features.shape[0]/360000:.1f} hours of speech, {device}", file=sys.stderr)

model_args = dict(latent_dim=args.latent_dim, symbol_period=args.symbol_period, w1_dec=args.w1_dec, tx_clip=args.tx_clip)
model = RADEV3(**model_args)
if args.initial_checkpoint:
    sd = torch.load(args.initial_checkpoint, map_location='cpu', weights_only=True)['state_dict']
    sd = {k: v for k, v in sd.items() if k.startswith(('core_encoder.', 'core_decoder.'))}
    missing, _ = model.load_state_dict(sd, strict=False)
    assert all('statefull' in k for k in missing), missing
model.to(device)
model.move_device(device)
params = [p for n, p in model.named_parameters() if 'statefull' not in n]
optimizer = torch.optim.Adam(params, lr=args.lr, betas=(0.8, 0.95), eps=1e-8)

# short warm up, then cosine decay
def lr_lambda(s):
    return min(1, (s + 1)/200)*(0.01 + 0.99*0.5*(1 + np.cos(np.pi*min(1, s/args.steps))))
scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda)

channel = HFChannel(model.Fs, "random")
seq = args.sequence_length
offsets = torch.arange(seq, device=device)[None, :]

def get_batch():
    B = args.batch_size
    st = torch.randint(0, features.shape[0] - seq, (B, 1), device=device)
    f = features[st + offsets].float()
    # auxiliary BPSK symbol, one per 40 ms frame
    aux = (2.*torch.randint(0, 2, (B, seq//model.enc_stride), device=device) - 1).repeat_interleave(model.enc_stride, dim=1)
    return torch.cat([f, aux[:, :, None]], dim=2)

def save(step, loss):
    # the stateful copies of the networks are created from these weights at run time
    sd = {k: v.half() if v.is_floating_point() else v for k, v in model.state_dict().items() if 'statefull' not in k}
    torch.save({'model_args': model_args, 'state_dict': sd, 'step': step, 'loss': loss, 'train_args': vars(args)}, f"{args.output}/model.pth")

log = open(f"{args.output}/log.txt", "w")
sums, t0 = torch.zeros(4, device=device), time.time()
for step in range(1, args.steps + 1):
    f = get_batch()
    pnr = args.pnr[0] + (args.pnr[1] - args.pnr[0])*torch.rand(args.batch_size, device=device)
    out = model(f, channel, pnr)
    loss = torch.mean(distortion_loss(f, out["features_hat"], peak_power=out["peak_power"]))
    optimizer.zero_grad(set_to_none=True)
    loss.backward()
    # a rare bad batch must not wreck a long run
    norm = torch.nn.utils.clip_grad_norm_(params, 5.0)
    if torch.isfinite(norm):
        optimizer.step()
    scheduler.step()
    with torch.no_grad():
        ber = torch.mean((f[:, :, 20]*out["features_hat"][:, :, 20] < 0).float())
        papr = 10*torch.log10(torch.mean(out["peak_power"])/torch.mean(out["av_power"]))
        sums += torch.stack([loss.detach(), ber, papr, torch.mean(out["peak_power"])])
    if step % 200 == 0:
        s = (sums/200).tolist()
        sums.zero_()
        line = f"{step:6d} loss {s[0]:.4f} BER {s[1]:.3f} PAPR {s[2]:.2f} dB peak {s[3]:.2f} {1e3*(time.time() - t0)/200:.0f} ms/step"
        t0 = time.time()
        print(line, file=log, flush=True)
        print(line, flush=True)
    if step % args.save_every == 0 or step == args.steps:
        save(step, s[0] if step >= 200 else float(loss))
