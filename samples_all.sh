cd ~/.cache/radae-v3/wt; export LC_ALL=C.UTF-8 PYTHONDONTWRITEBYTECODE=1 MPLBACKEND=Agg CUDA_VISIBLE_DEVICES="" OMP_NUM_THREADS=1
for mode in page loss; do for l in en_us fr_fr de_de es_419 ru_ru ar_eg cmn_hans_cn ja_jp; do echo "../venv/bin/python ../samples.py $mode $l > ../${mode}_$l.txt"; done; done | nice -n 15 xargs -P 5 -d '\n' -I{} sh -c '{} 2>&1'
cat ../page_*.txt | grep -E "^RES|Error" | awk -F'\t' '{print $2,$3,$4,$5,$6}' | paste - - ; cat ../loss_*.txt | grep -E "^LANG|Error"
