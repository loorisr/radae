
# silence then speech, no interference: loss in the first and next seconds of speech, paired over settings
import sys,os; sys.path.insert(0,'.')
import numpy as np, torch
from radae import distortion_loss
from radae.channel import HFChannel
from radae.model_v3 import load_model
from radae_v3 import RADEv3Receiver, RADEv3Transmitter
torch.set_num_threads(1); ch,snr,N=sys.argv[1],float(sys.argv[2]),int(sys.argv[3]); V=[dict((k,float(v)) for k,v in (q.split('=') for q in x.split(','))) for x in sys.argv[4:]]
X=np.load('../fleurs.npy'); B=[np.load('../bg.npy'),np.load('../bgs.npy')]; rng=np.random.default_rng(9); mt,mr=load_model('v3/model.pth'),load_model('v3/model.pth'); res=[[] for _ in V]
for s in range(N):
    f=np.concatenate([B[s%2][int(rng.integers(96))][:300],X[s%len(X)]]); f=torch.from_numpy(np.concatenate([f,-np.ones((len(f),1))],1).astype(np.float32)); t=RADEv3Transmitter(mt); x=np.concatenate([np.zeros(3000)]+[t.transmit_frame(f[None,j:j+4]) for j in range(0,len(f),4)]); P=np.mean(abs(x)**2)
    torch.manual_seed(s); r=HFChannel(8000,ch,timing_jitter=0,foff_max=0,gain_dB=(0,0))(torch.tensor(x*np.exp(2j*np.pi*20*np.arange(len(x))/8000),dtype=torch.complex64)[None],torch.tensor([snr-10*np.log10(P)]))[0].numpy()
    for v,o in zip(V,res):
        R=RADEv3Receiver(mr)
        for k,z in v.items(): setattr(R,k,z)
        n=0; H=[]; W=[]
        while n+R.nin<=len(r):
            k=R.nin; h=R.process(r[n:n+k]); n+=k
            if h is not None: H.append(h[:,:20]); W.append(R.c.interference[3:-3].sum())
        h=torch.from_numpy(np.concatenate(H).copy()); d=len(f)-len(h); L=lambda a,b: float(distortion_loss(a[None],b[None])); g=min((L(f[len(f)-400:len(f)-200,:20],h[len(f)-400-g:len(f)-200-g]),g) for g in range(max(0,d-12),min(len(f)-450,d+13)))[1]
        o.append([L(f[q:q+100,:20],h[q-g:q-g+100]) if q-g>=0 else np.nan for q in(300,400)]+[np.mean(W)])
for v,o in zip(V,res): o=np.array(o); ok=~np.isnan(np.array(res)[:,:,0]).any(0); print(ch,snr,v,f'first second: mean {o[ok,0].mean():.3f} median {np.median(o[ok,0]):.3f} worst {o[ok,0].max():.2f}, over 1: {100*np.mean(o[ok,0]>1):.0f}%; second: {o[ok,1].mean():.3f}; nulled per symbol {o[:,2].mean():.3f}; no sync before speech {100*np.mean(~ok):.0f}%',flush=True)
