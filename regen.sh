bash ~/.cache/radae-v3/samples_all.sh > ~/.cache/radae-v3/fin/samples.txt 2>&1
cd ~/.cache/radae-v3/wt; export PYTHONDONTWRITEBYTECODE=1 MPLBACKEND=Agg CUDA_VISIBLE_DEVICES="" OMP_NUM_THREADS=1
nice -n 15 ../venv/bin/python ../e2e.py ../t2/final.pth ../fin/e2e8 "awgn -2,0,5,15" "mpg 3" "mpp 2,8" "mpd 5" 6 > ../fin/E2E8.txt 2>&1
grep -hE "^ru_ru good|^de_de good" ../fin/samples.txt; grep -c "^LANG" ../fin/samples.txt; grep PNR ../fin/E2E8.txt
