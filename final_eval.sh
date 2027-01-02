cd ~/.cache/radae-v3/wt; export LC_ALL=C PYTHONDONTWRITEBYTECODE=1 MPLBACKEND=Agg CUDA_VISIBLE_DEVICES="" OMP_NUM_THREADS=1
for c in awgn mpg mpp mpd; do nice -n 15 ../venv/bin/python evaluate_v3.py ../dev.npy 250725/checkpoints/checkpoint_epoch_200.pth ../ft_v2geom/model.pth ../t2/final.pth --peak --channels $c --snr -4 -2 0 2 5 10 20 > ../fin/EV_$c.txt 2>&1 & done; wait
nice -n 15 ../venv/bin/python ../e2e.py ../t2/final.pth ../fin/e2e "awgn -2,0,5,15" "mpg 3" "mpp 2,8" "mpd 5" 6 > ../fin/E2E.txt 2>&1
