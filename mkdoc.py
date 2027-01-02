import re,os
H=os.path.expanduser('~/.cache/radae-v3'); W=H+'/wt'
E={}
for l in open(H+'/fin/E2E8.txt'):
    m=re.match(r'(\w+) PNR\s+(-?\d+) \| v2 loss ([\d.]+) .*?decoded\s+(\d+)% \| v2opt loss ([\d.]+) .*? \| v3 loss ([\d.]+) .*?decoded\s+(\d+)%',l)
    if m: E[m[1].upper(),int(m[2])]=(m[3],m[5],m[6],m[4],m[7])
R={}
for l in open(H+'/fin/E2E_r.txt'):
    m=re.match(r'(\w+) PNR\s+(-?\d+) .*?v2opt loss ([\d.]+)',l)
    if m: R[m[1].upper(),int(m[2])]=m[3]
assert len(E)==8 and len(R)==8
LN=dict(en_us='English',fr_fr='French',de_de='German',es_419='Spanish',ru_ru='Russian',ar_eg='Arabic',cmn_hans_cn='Mandarin',ja_jp='Japanese'); FR=dict(en_us='Anglais',fr_fr='Français',de_de='Allemand',es_419='Espagnol',ru_ru='Russe',ar_eg='Arabe',cmn_hans_cn='Mandarin',ja_jp='Japonais')
G={}
for l in open(H+'/fin/samples.txt'):
    if l.startswith('LANG\t'): p=[x for x in l.rstrip('\n').split('\t') if x]; G[p[1],p[2]]=(float(p[5]),float(p[8]))
assert len(G)==32
b=lambda a,c: (f'**{c}**' if float(c)<float(a)-.004 else c)
lang=lambda N: '\n'.join(f'| {N[k]} | '+' | '.join(f'{G[k,c][0]:.2f}, {G[k,c][1]:.2f}' for c in('good','weak','fading','severe'))+' |' for k in LN)
p=W+'/README_v3.md'; s=open(p).read()
def r(a,c):
    global s
    assert s.count(a)==1,(s.count(a),a); s=s.replace(a,c)
for k,(v2,vo,v3,d2,d3) in E.items():
    s,n=re.subn(rf'\| {k[0]} \| {k[1]} \| [\d.]+ \| [*\d.]+ \| \d+%, \d+% \|',f'| {k[0]} | {k[1]} | {v2} | {b(v2,v3)} | {d2}%, {d3}% |',s); assert n==1,k
    s,n=re.subn(rf'\| {k[0]} \| {k[1]} \| [\d.]+ \| [\d.]+ \| [\d.]+ \| [\d.]+ \|',f'| {k[0]} | {k[1]} | {v2} | {vo} | {R[k]} | {v3} |',s); assert n==1,k
r('It has only been tested with simulated channels.  It has not been tested on air.','It has only been tested with simulated channels.  It has not been tested on air.\n\n**[Listen to samples](https://loorisr.github.io/radae/)** of V2 and V3 in eight languages.')
r('# Retraining V2\n','''**Other languages.** V3 was only trained on English.  One minute of speech in each language from the [FLEURS](https://huggingface.co/datasets/google/fleurs) test set, complete receivers, V2 then V3 in each cell:

| | AWGN 15 dB | AWGN -2 dB | MPP 2 dB | MPD 5 dB |
|---|---|---|---|---|
'''+lang(LN)+'''

# Retraining V2
''')
r('* Carriers much stronger than the median are nulled, they have interference on them.\n','''* Without speech the encoder sends almost the same symbol again and again, so there are several timings that look right, and little to learn from each symbol.  The receiver tests up to 5 timings at once, and gives repeated symbols less weight.
* Carriers much stronger than the median are nulled, they have interference on them.  This only looks at symbols that change.
''')
a=s.index('* Acquisition takes'); c=s.index('* No false acquisitions in one hour')
s=s[:a]+'''* Acquisition takes 0.4 s on average on AWGN at a SNR of 7 dB, 0.6 to 0.9 s on MPP and MPD channels, and occasionally up to 4 s.
* False locks: 1 of 1000 simulated overs locked to the wrong timing.  The receiver is designed to correct this.  @@SIL@@
'''+s[c:]
r('Trained on about 100 hours of read English speech, from one corpus.  Other languages and noisy microphones have not been tested.','Trained on about 100 hours of read English speech, from one corpus, with few pauses.  Noisy microphones have not been tested.')
r('python3 train_align_v3.py train.npy v3/model.pth\n','python3 train_align_v3.py train.npy v3/model.pth --lpcnet_demo build/src/lpcnet_demo\n')
sil=open(H+'/fin/SIL.txt').read().strip(); r('@@SIL@@',sil.split('\n')[0]); open(p,'w').write(s)
t=lambda k: f'| {k[0]}, {k[1]} dB | {E[k][0]} | {R[k]} | {E[k][2]} |'.replace('.',',')
f=open(H+'/rapport.tmpl').read().replace('@@E2E@@','\n'.join(t(k) for k in E)).replace('@@LANG@@',lang(FR).replace('.',',').replace(', ',' / ')).replace('@@SIL@@',sil.split('\n')[1])
open(W+'/doc/rapport_v3.md','w').write(f); print('ok'); assert '@@' not in s+f
