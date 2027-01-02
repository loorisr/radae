# RADE V3 workspace

Test scripts, raw results and training logs behind `README_v3.md` on the `v3` branch. Kept as a record: the scripts are rough, and not meant to be merged.

They expect this layout in `~/.cache/radae-v3`, and most are run from `wt`:

* `wt/`: worktree of the `v3` branch. `venv/`: Python environment. `ct/1/build/src/lpcnet_demo`: lpcnet_demo build.
* `train.npy`, `dev.npy`: features from `prepare_features_v3.py`, LibriSpeech train-clean-100 and dev-clean.
* `bg.npy`, `fleurs.npy`: made by `mkbg.py` and `mkfl.py` from FLEURS speech in `fleurs/`.
* `t2/final.pth`: the same file as `v3/model.pth` on the `v3` branch.
* The `.txt` files in `results/` were in `fin/`, except `page_*.txt` and `loss_*.txt`, which were at the top level.

These inputs are not in this branch: the `.npy` files, `bgs.npy` (background features), `work/feat.f32` and `t2/f.f32` (test speech features).

| Script | Purpose |
|---|---|
| `e2e.py` | V2 against V3, complete receivers, same peak power |
| `acq.py` | acquisition time and false locks |
| `pause.py`, `onset.py` | silence inside and before speech |
| `tint.py`, `sine_v2.py` | interference threshold, V2 with an interfering carrier |
| `samples.py`, `samples_all.sh` | audio samples and loss for each language |
| `mkpage.py`, `mkdoc.py`, `rapport.tmpl` | listening page and documents |
| `final_eval.sh`, `regen.sh` | run the final evaluations |
