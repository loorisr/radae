# audio samples and loss per language, V2 (tx2.py/rx2.py) against V3, same speech, fading and noise, equal peak power
# samples.py page|loss langs...      run from the v3 worktree
import sys,os,csv,subprocess; sys.path.insert(0,'.')
import numpy as np, torch, soundfile as sf
from radae import distortion_loss
from radae.channel import HFChannel
from radae.model_v3 import load_model
from radae_v3 import RADEv3Receiver, RADEv3Transmitter
torch.set_num_threads(1); H=os.path.expanduser('~/.cache/radae-v3'); LP=H+'/ct/1/build/src/lpcnet_demo'; V2='250725/checkpoints/checkpoint_epoch_200.pth'; PY=sys.executable
mode,langs=sys.argv[1],sys.argv[2:]; O=H+'/page_audio'; os.makedirs(O,exist_ok=True)
CONDS=[('good','awgn',15.),('weak','awgn',-2.),('fading','mpp',2.),('severe','mpd',5.)]
ALL='en_us fr_fr de_de es_419 ru_ru ar_eg cmn_hans_cn ja_jp'.split()
def q(a): subprocess.run(a,stdout=subprocess.DEVNULL,stderr=subprocess.DEVNULL,check=True)
def utts(l):
    o=[]
    for r in csv.reader(open(f'{H}/fleurs/{l}/test.tsv'),delimiter='\t',quoting=csv.QUOTE_NONE):
        fn=f'{H}/fleurs/{l}/wav/{r[1]}'
        if not os.path.exists(fn): continue
        try: x,fs=sf.read(fn,dtype='float32')
        except Exception: continue
        if fs==16000 and len(x)==int(r[5]): o.append((r[1],r[2],r[6],x*min(.063/np.sqrt(np.mean(x**2)),.9/np.max(abs(x)))))
    return o
def feats(x,t):
    (x*32767).astype(np.int16).tofile(t+'.s16'); q([LP,'-features',t+'.s16',t+'.f32']); f=np.fromfile(t+'.f32',np.float32).reshape(-1,36); f=f[:len(f)//4*4]; f.tofile(t+'.f32'); return f
def synth(h,t):
    g=np.zeros((len(h),36),np.float32); g[:,:20]=h[:,:20]; g.tofile(t+'.g32'); q([LP,'-fargan-synthesis',t+'.g32',t+'.o16']); return np.fromfile(t+'.o16',np.int16).astype(np.float32)/32768
def tx(f,t):
    q([PY,'tx2.py',V2,t+'.f32',t+'.c64']); a=torch.from_numpy(np.concatenate([f[:,:20],-np.ones((len(f),1),np.float32)],1)); m=RADEv3Transmitter(load_model('v3/model.pth'))
    return {'v2':np.fromfile(t+'.c64',np.complex64)[:len(f)*80],'v3':np.concatenate([m.transmit_frame(a[None,i:i+4]) for i in range(0,len(a),4)])}
def chan(x,ch,pnr,seed):
    x=x/np.quantile(abs(x),.9999); y=np.zeros(len(x)+4800,np.complex64); y[4000:4000+len(x)]=x; y=y*np.exp(2j*np.pi*12*np.arange(len(y))/8000); g=torch.Generator().manual_seed(seed); torch.manual_seed(seed)
    return HFChannel(8000,ch,timing_jitter=0,foff_max=0,gain_dB=(0,0),generator=g)(torch.tensor(y,dtype=torch.complex64)[None],torch.tensor([pnr]))[0].numpy().astype(np.complex64)
def rx(v,r,t):
    if v=='v2':
        if os.path.exists(t+'.r32'): os.remove(t+'.r32')
        r.tofile(t+'.r64'); q([PY,'rx2.py',V2,'250725a_ml_sync',t+'.r64',t+'.r32','--agc','--quiet','--hangover','75']); return np.fromfile(t+'.r32',np.float32).reshape(-1,36)[:,:20] if os.path.exists(t+'.r32') else np.zeros((0,20),np.float32)
    R=RADEv3Receiver(load_model('v3/model.pth')); n=0; o=[]
    while n+R.nin<=len(r):
        k=R.nin; h=R.process(r[n:n+k]); n+=k
        if h is not None: o.append(h[:,:20])
    return np.concatenate(o) if o else np.zeros((0,20),np.float32)
L=lambda a,b: float(distortion_loss(torch.from_numpy(a[None].copy()),torch.from_numpy(b[None].copy())))
for l in langs:
    U=utts(l); t=f'{O}/tmp_{l}'; li=ALL.index(l)
    if mode=='page':
        # first intact utterance of 6 to 11 seconds, alternating female and male speakers
        want=['FEMALE','MALE'][li%2]; c=[u for u in U if 6<=len(u[3])/16000<=11]; u=([x for x in c if x[2]==want] or c)[0]; rng=np.random.default_rng(0)
        LEAD=3.; x=np.concatenate([np.zeros(int(LEAD*16000)),u[3],np.zeros(8000)]).astype(np.float32)+rng.standard_normal(int(LEAD*16000)+len(u[3])+8000).astype(np.float32)*1e-4
        f=feats(x,t); a=int(LEAD*16000); b=a+len(u[3]); sv=lambda n,y: sf.write(f'{O}/{l}_{n}.mp3',y,16000,format='MP3',subtype='MPEG_LAYER_III',bitrate_mode='CONSTANT',compression_level=.55)
        sv('original',u[3]); y=synth(f,t); sv('vocoder',y[a:b]); T=tx(f,t); print('UTT',l,u[0],u[2],round(len(u[3])/16000,1),u[1],sep='\t')
        for ci,(n,ch,p) in enumerate(CONDS):
            for v in('v2','v3'):
                h=rx(v,chan(T[v],ch,p,100*li+ci),t); d=len(f)-len(h); best=min((L(f[max(0,g):][:len(h)][:min(len(h),len(f)-g),:20],h[:len(f)-g][:, :20]),g) for g in range(max(0,d-12),d+13) if len(f)-g>200)
                g=best[1]; y=np.zeros(len(x)+20000,np.float32); w=synth(h,t); y[g*160:g*160+len(w)]=w[:len(y)-g*160]; sv(f'{n}_{v}',y[a:b]); s=f[int(LEAD*100):int(b/160),:20]; hh=np.zeros_like(f[:,:20]); k=h[:len(f)-g]; hh[g:g+len(k)]=k; print('RES',l,n,v,f'loss {L(s,hh[int(LEAD*100):int(b/160)]):.3f}',f'starts {g/100-LEAD:+.2f} s',f'end lag {d-g}',sep='\t',flush=True)
    else:
        x=np.concatenate([u[3] for u in U])[:60*16000]; f=feats(x,t); T=tx(f,t); W=torch.from_numpy(f[:,:20].copy()).unfold(0,100,1).transpose(1,2)
        for ci,(n,ch,p) in enumerate(CONDS):
            s=''
            for v in('v2','v3'):
                h=rx(v,chan(T[v],ch,p,5000+100*li+ci),t); B=[]
                for i in range(50,len(h)-99,100):
                    c=torch.from_numpy(h[i:i+100].copy())[None]; lo=max(0,i-50); w=W[lo:lo+len(f)-len(h)+150]; B.append(float(distortion_loss(w,c.expand(len(w),-1,-1)).min()))
                s+=f'\t{v}\t{np.mean(B) if B else np.nan:.3f}\t{100*len(h)/len(f):.0f}%'
            print('LANG',l,n,f'{len(f)/100:.0f}s',s,sep='\t',flush=True)
    for e in('.s16','.f32','.c64','.r64','.r32','.g32','.o16'):
        if os.path.exists(t+e): os.remove(t+e)
