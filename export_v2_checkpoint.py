"""
  Make a checkpoint for tx2.py/rx2.py from a model trained by train_v3.py with the V2 waveform.
  The V2 frame sync network and receiver are used unchanged, but both ends need the new weights.

  python3 train_v3.py train.npy v2_train --symbol_period 0.02 --lr 0.0015 \
          --initial-checkpoint 250725/checkpoints/checkpoint_epoch_200.pth
  python3 export_v2_checkpoint.py 250725/checkpoints/checkpoint_epoch_200.pth v2_train/model.pth v2_retrained/model.pth
  python3 tx2.py v2_retrained/model.pth features_in.f32 tx.iqf32 --tx_clip 1.0
  python3 rx2.py v2_retrained/model.pth 250725a_ml_sync tx.iqf32 features_out.f32 --agc --cp_combine
"""

import argparse
import torch

parser = argparse.ArgumentParser()
parser.add_argument('v2', type=str, help='V2 checkpoint the training started from')
parser.add_argument('model', type=str, help='model.pth from train_v3.py --symbol_period 0.02')
parser.add_argument('output', type=str)
args = parser.parse_args()

checkpoint = torch.load(args.v2, map_location='cpu', weights_only=True)
new = torch.load(args.model, map_location='cpu', weights_only=True)
assert new['model_args']['symbol_period'] == 0.02, "not the V2 waveform"
weights = {k: v.float() for k, v in new['state_dict'].items() if k.startswith(('core_encoder.', 'core_decoder.'))}
for k, v in weights.items():
    assert checkpoint['state_dict'][k].shape == v.shape, k
checkpoint['state_dict'].update(weights)
torch.save(checkpoint, args.output)
print(f"replaced {len(weights)} tensors")
