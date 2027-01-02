import glob,html,os,re,shutil,json
H=os.path.expanduser('~/.cache/radae-v3'); D=H+'/pages'; os.makedirs(D+'/audio',exist_ok=True)
NAMES=[('en_us','English','en'),('fr_fr','French','fr'),('de_de','German','de'),('es_419','Spanish (Latin America)','es'),('ru_ru','Russian','ru'),('ar_eg','Arabic (Egypt)','ar'),('cmn_hans_cn','Mandarin Chinese','zh-Hans'),('ja_jp','Japanese','ja')]
CONDS=[('good','Good signal','AWGN, 15 dB'),('weak','Weak signal','AWGN, -2 dB'),('fading','Weak, with fading','MPP, 2 dB'),('severe','Severe fading','MPD, 5 dB')]
utt={};loss={}
for f in glob.glob(H+'/page_*.txt'):
    for l in open(f):
        if l.startswith('UTT\t'): _,k,fn,g,s,t=l.rstrip('\n').split('\t'); utt[k]=(fn,g.lower(),s,t)
for f in glob.glob(H+'/loss_*.txt'):
    for l in open(f):
        if l.startswith('LANG\t'): p=[x for x in l.rstrip('\n').split('\t') if x]; loss[p[1],p[2]]=(float(p[5]),float(p[8]))
assert len(utt)==8 and len(loss)==32,(len(utt),len(loss))
def btn(k,n,label,kind): return f'<a class="p {kind}" href="audio/{k}_{n}.mp3" aria-label="Play {label}"><span class="i" aria-hidden="true"></span><span>{html.escape(label.split(",")[-1].strip())}</span></a>'
cards=''
for k,name,lg in NAMES:
    fn,g,s,t=utt[k]
    for f in ['original','vocoder']+[f'{c[0]}_{v}' for c in CONDS for v in('v2','v3')]: shutil.copyfile(f'{H}/page_audio/{k}_{f}.mp3',f'{D}/audio/{k}_{f}.mp3')
    rows=''.join(f'<tr><th scope="row">{a}<small>{b}</small></th><td>{btn(k,c+"_v2",name+", "+a.replace(",","")+", V2","v2")}</td><td>{btn(k,c+"_v3",name+", "+a.replace(",","")+", V3","v3")}</td></tr>' for c,a,b in CONDS)
    cards+=f'''<section class="card" id="{k}" data-len="{s}"><h2>{name}</h2><p class="t" lang="{lg}" dir="auto">{html.escape(t)}</p>
<p class="m">{g.capitalize()} speaker, {s} s</p>
<div class="ref">{btn(k,"original",name+", Original","o")}{btn(k,"vocoder",name+", Vocoder only","o")}</div>
<table><thead><tr><td></td><th scope="col">V2</th><th scope="col">V3</th></tr></thead><tbody>{rows}</tbody></table>
<div class="bar"><input type="range" min="0" max="1000" value="0" aria-label="Position in the {name} sample"><output>0.0 s</output></div></section>
'''
lt=''.join('<tr><th scope="row">'+n+'</th>'+''.join(f'<td>{loss[k,c[0]][0]:.2f}</td><td>{loss[k,c[0]][1]:.2f}</td>' for c in CONDS)+'</tr>' for k,n,_ in NAMES)
page=f'''<!DOCTYPE html>
<html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1"><title>RADE V3 listening samples</title>
<meta name="description" content="Speech in eight languages sent over simulated HF radio channels with RADE V2 and the experimental RADE V3.">
<style>
:root{{color-scheme:light dark;--bg:#f6f7f5;--fg:#1d2420;--mut:#5b665f;--card:#fff;--line:#d9dfda;--v2:#8a5a00;--v3:#00695c;--o:#44505a}}
@media(prefers-color-scheme:dark){{:root{{--bg:#141816;--fg:#e6ebe7;--mut:#9ba8a0;--card:#1d2320;--line:#333d37;--v2:#f0b65a;--v3:#5cd0bd;--o:#b3c0cb}}}}
*{{box-sizing:border-box}}body{{margin:0;background:var(--bg);color:var(--fg);font:16px/1.55 system-ui,sans-serif}}
main{{max-width:1080px;margin:0 auto;padding:32px 16px 64px}}h1{{font-size:1.9rem;line-height:1.2;margin:0 0 12px}}h2{{font-size:1.15rem;margin:0}}
.intro{{max-width:68ch}}a{{color:var(--v3)}}
.grid{{display:grid;grid-template-columns:repeat(auto-fill,minmax(min(100%,330px),1fr));gap:16px;margin:28px 0 40px}}
.card{{background:var(--card);border:1px solid var(--line);border-radius:10px;padding:16px;display:flex;flex-direction:column}}
.t{{margin:8px 0 4px;min-height:4.6em}}.m{{margin:0 0 12px;color:var(--mut);font-size:.85rem}}
.ref{{display:grid;grid-template-columns:1fr 1fr;gap:8px;margin-bottom:8px}}
.card table{{width:100%;border-collapse:collapse}}.card th{{font-weight:600;font-size:.9rem;text-align:left;padding:4px 0}}.card thead th{{text-align:center;color:var(--mut)}}
.card th small{{display:block;font-weight:400;color:var(--mut)}}.card td{{padding:4px 0 4px 8px;width:84px}}
.p{{display:flex;align-items:center;justify-content:center;gap:8px;min-height:44px;border:1.5px solid var(--c);border-radius:8px;color:var(--c);text-decoration:none;font-weight:600;font-size:.9rem;padding:0 8px}}
.v2{{--c:var(--v2)}}.v3{{--c:var(--v3)}}.o{{--c:var(--o)}}
.p:hover{{background:color-mix(in srgb,var(--c) 12%,transparent)}}.p:focus-visible,input:focus-visible{{outline:3px solid var(--c,var(--v3));outline-offset:2px}}
.p.on{{background:var(--c);color:var(--card)}}
.i{{width:0;height:0;border-left:10px solid currentColor;border-top:6px solid transparent;border-bottom:6px solid transparent}}.on .i{{border:0;width:10px;height:12px;border-left:3px solid currentColor;border-right:3px solid currentColor}}
.bar{{display:flex;gap:10px;align-items:center;margin-top:auto;padding-top:12px}}.bar input{{flex:1;min-width:0;accent-color:var(--v3)}}output{{font-variant-numeric:tabular-nums;color:var(--mut);font-size:.85rem;min-width:3.4em;text-align:right}}
.w{{overflow-x:auto}}.l{{border-collapse:collapse;font-variant-numeric:tabular-nums;font-size:.92rem;white-space:nowrap}}.l th,.l td{{padding:5px 10px;border-bottom:1px solid var(--line);text-align:right}}.l th[scope=row]{{text-align:left;font-weight:500}}.l thead th[colspan]{{text-align:center}}
.l td:nth-child(odd){{font-weight:600;color:var(--v3)}}
</style></head><body><main>
<h1>RADE V3 listening samples</h1>
<div class="intro"><p>The same sentences sent over the same simulated HF radio channels with RADE V2, and with the experimental <a href="https://github.com/loorisr/radae/blob/v3/README_v3.md">RADE V3</a>. Both have the same transmitter peak power, fading and noise.</p>
<p>Press a button to play it. Press another in the same card while it plays to switch at the same place in the sentence.</p></div>
<div class="grid">
{cards}</div>
<div class="intro"><h2>How the samples were made</h2>
<ul><li>The levels are the ratio of peak power to noise in a 3 kHz bandwidth. AWGN is noise only. MPP is two paths 2 ms apart with 1 Hz of fading, and MPD is two paths 4 ms apart with 2 Hz of fading.</li>
<li>&ldquo;Vocoder only&rdquo; is the FARGAN vocoder that V2 and V3 both use, without the radio link. It is the best either can do.</li>
<li>Each sentence is the first one of 6 to 11 seconds in the part of the dataset we downloaded, from alternate female and male speakers where there was one. The fading and noise were set before listening, and no sample was replaced because of how it sounds.</li>
<li>There are 3 seconds of silence before each sentence, for the receiver to sync in. Both receivers were in sync before the sentence in all of these samples.</li>
<li>This is a simulation. V3 has not been tested on air, and its model was trained on English speech only.</li></ul>
<h2>Loss for each language</h2>
<p>About one minute of speech from several speakers, V2 then V3 (bold). Lower is better. This is the error in the vocoder features, and only a rough guide to how it sounds.</p></div>
<div class="w"><table class="l"><thead><tr><td></td>{"".join(f'<th colspan="2" scope="col">{a}</th>' for _,a,_ in CONDS)}</tr></thead><tbody>{lt}</tbody></table></div>
<div class="intro"><h2 style="margin-top:28px">Speech data</h2>
<p>The sentences are from the test set of <a href="https://huggingface.co/datasets/google/fleurs">FLEURS</a> (A. Conneau et al., 2022), used under the <a href="https://creativecommons.org/licenses/by/4.0/">CC BY 4.0</a> licence. Their level was changed, the processed versions passed through the vocoder and simulated radio channel, and all were encoded as MP3.</p></div>
</main><script>
let cur=null;
const stop=()=>{{if(!cur)return;cur.a.pause();cur.b.classList.remove('on');cur=null}};
document.querySelectorAll('.card').forEach(card=>{{
  const bar=card.querySelector('input'),out=card.querySelector('output'),len=+card.dataset.len;
  const show=t=>{{bar.value=1000*t/len;out.textContent=t.toFixed(1)+' s'}};
  card.querySelectorAll('.p').forEach(b=>b.addEventListener('click',e=>{{
    e.preventDefault();
    if(cur&&cur.b===b){{stop();return}}
    const same=cur&&cur.card===card;let t=same?cur.a.currentTime:bar.value/1000*len;if(t>len-.2)t=0;stop();
    const a=new Audio(b.href),me={{a,b,card}};cur=me;b.classList.add('on');
    a.addEventListener('loadedmetadata',()=>{{if(t>0)a.currentTime=t}},{{once:true}});
    a.addEventListener('timeupdate',()=>{{if(cur===me)show(a.currentTime)}});
    a.addEventListener('ended',()=>{{if(cur===me){{stop();show(0)}}}});
    a.play().catch(()=>{{if(cur===me)stop()}});
  }}));
  bar.addEventListener('input',()=>{{const t=bar.value/1000*len;out.textContent=t.toFixed(1)+' s';if(cur&&cur.card===card)cur.a.currentTime=t}});
}});
</script></body></html>
'''
open(D+'/index.html','w').write(page); open(D+'/.nojekyll','w').close(); print('ok',len(os.listdir(D+'/audio')))
