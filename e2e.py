# end to end V2 (tx2.py/rx2.py) against V3, same speech, same fading and noise, equal peak power
# e2e.py model outdir "chan pnr,pnr,.." n_seeds [v2opts]
import sys,os,subprocess; sys.path.insert(0,'.')
import numpy as np, torch
from concurrent.futures import ThreadPoolExecutor
from radae import distortion_loss
from radae.channel import HFChannel
from radae.model_v3 import load_model
from radae_v3 import RADEv3Receiver, RADEv3Transmitter
torch.set_num_threads(1); V2=os.environ.get('V2CK','250725/checkpoints/checkpoint_epoch_200.pth'); CLIP=os.environ.get('CLIP','0.8'); PY=sys.executable
model,out,spec,ns=sys.argv[1],sys.argv[2],sys.argv[3:-1],int(sys.argv[-1]); os.makedirs(out,exist_ok=True); m=load_model(model)
X=np.fromfile('../work/feat.f32',np.float32).reshape(-1,36); SEC=20
def q(a): subprocess.run(a,stdout=subprocess.DEVNULL,stderr=subprocess.DEVNULL)
def prep(s):
    f=X[(s*911)%(len(X)-SEC*100):][:SEC*100]; f.tofile(f'{out}/f{s}.f32'); q([PY,'tx2.py',V2,f'{out}/f{s}.f32',f'{out}/t2_{s}.c64']); q([PY,'tx2.py',V2,f'{out}/f{s}.f32',f'{out}/t2c_{s}.c64','--tx_clip',CLIP])
    a=torch.from_numpy(np.concatenate([f[:,:20],-np.ones((len(f),1),np.float32)],1)); t=RADEv3Transmitter(load_model(model)); np.concatenate([t.transmit_frame(a[None,i:i+4]) for i in range(0,len(a),4)]+[t.eoo()]).tofile(f'{out}/t3_{s}.c64')
def rx(job):
    ch,pnr,s,sysn=job; x=np.fromfile(f"{out}/{dict(v2='t2',v2opt='t2c',v3='t3')[sysn]}_{s}.c64",np.complex64); x=x/np.quantile(abs(x),.9999); y=np.zeros(8000*(SEC+3),np.complex64); y[4000:4000+len(x)]=x
    g=torch.Generator().manual_seed(1000*s+7); fo=float(np.random.default_rng(s).uniform(-25,25)); y=y*np.exp(2j*np.pi*fo*np.arange(len(y))/8000)
    with lock: torch.manual_seed(s); r=HFChannel(8000,ch,timing_jitter=0,foff_max=0,gain_dB=(0,0),generator=g)(torch.tensor(y,dtype=torch.complex64)[None],torch.tensor([float(pnr)]))[0].numpy()
    fn=f'{out}/{sysn}_{ch}_{pnr}_{s}'
    if sysn=='v3':
        R=RADEv3Receiver(load_model(model)); n=0; o=[]
        while n+R.nin<=len(r):
            k=R.nin; h=R.process(r[n:n+k]); n+=k
            if h is not None and n<4000+SEC*8000: o.append(h[:,:20])
        h=np.concatenate(o) if o else np.zeros((0,20),np.float32)
    else:
        r[:4000+SEC*8000].tofile(fn+'.c64'); q([PY,'rx2.py',V2,'250725a_ml_sync',fn+'.c64',fn+'.f32','--agc','--quiet','--hangover','75']+(['--cp_combine'] if sysn=='v2opt' else [])); os.remove(fn+'.c64')
        h=np.fromfile(fn+'.f32',np.float32).reshape(-1,36)[:,:20] if os.path.exists(fn+'.f32') else np.zeros((0,20),np.float32)
    f=torch.from_numpy(X[(s*911)%(len(X)-SEC*100):][:SEC*100,:20].copy()); h=torch.from_numpy(h.copy()); L=[]
    for i in range(50,len(h)-99,100):
        c=h[i:i+100]; w=f.unfold(0,100,1).transpose(1,2); L.append(float(distortion_loss(w,c[None].expand(len(w),-1,-1)).min()))
    return job,L,len(h)/len(f)
import threading; lock=threading.Lock()
with ThreadPoolExecutor(4) as ex:
    list(ex.map(prep,range(ns)))
    jobs=[(ch,float(p),s,k) for sp in spec for ch,ps in [sp.split()] for p in ps.split(',') for s in range(ns) for k in('v2','v2opt','v3')]; res=list(ex.map(rx,jobs))
for sp in spec:
    ch,ps=sp.split()
    for p in ps.split(','):
        print(f'{ch} PNR {p:>4}',end='')
        for k in('v2','v2opt','v3'):
            r=[(L,c) for j,L,c in res if j[0]==ch and j[1]==float(p) and j[3]==k]; a=np.array(sum([L for L,_ in r],[])); print(f" | {k} loss {np.mean(a) if len(a) else np.nan:.3f} med {np.median(a) if len(a) else np.nan:.3f} decoded {100*np.mean([c for _,c in r]):3.0f}%",end='')
        print()
