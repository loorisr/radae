# paired test of the interference threshold, no interference present
import sys; sys.path.insert(0,'.')
import numpy as np, torch
from radae import distortion_loss
from radae.channel import HFChannel
from radae.model_v3 import load_model
from radae_v3 import RADEv3Receiver, RADEv3Transmitter
torch.set_num_threads(1); M='../t2/final.pth'; ch,snr,N=sys.argv[1],float(sys.argv[2]),int(sys.argv[3]); T=[float(x) for x in sys.argv[4:]]
X=np.load('../dev.npy',mmap_mode='r'); rng=np.random.default_rng(3); SEC=16; mt=load_model(M); mr=load_model(M); L={t:[] for t in T}; F={t:[] for t in T}
for s in range(N):
    i=int(rng.integers(0,len(X)-SEC*100)); f=torch.from_numpy(np.concatenate([X[i:i+SEC*100,:20],-np.ones((SEC*100,1))],1).astype(np.float32)); t=RADEv3Transmitter(mt); x=np.concatenate([np.zeros(3000)]+[t.transmit_frame(f[None,j:j+4]) for j in range(0,SEC*100,4)]); P=np.mean(abs(x[3000:])**2)
    torch.manual_seed(s); r=HFChannel(8000,ch,timing_jitter=0,foff_max=0,gain_dB=(0,0))(torch.tensor(x*np.exp(2j*np.pi*20*np.arange(len(x))/8000),dtype=torch.complex64)[None],torch.tensor([snr-10*np.log10(P)]))[0].numpy()
    for ti in T:
        rx=RADEv3Receiver(mr); rx.TINT=ti; n=0; o={}; fl=0
        while n+rx.nin<=len(r):
            k=rx.nin; h=rx.process(r[n:n+k]); n+=k
            if h is not None: o[n]=h[:,:20]; fl+=np.sum(rx.interference[3:-3])
        L[ti].append(o); F[ti].append(fl/max(len(o),1)/28)
    # score over the frames common to all
    h0=np.concatenate(list(L[T[0]][-1].values())); best=None; w=f[:,:20]
    for ti in T:
        h=torch.from_numpy(np.concatenate(list(L[ti][-1].values())).copy()); n=len(h); off=[float(distortion_loss(w[None,q:q+600],h[None,-700:-100])) for q in range(SEC*100-700-60,SEC*100-700+1)] if n>1000 else [np.nan]; L[ti][-1]=min(off)
for ti in T: d=np.array(L[ti])-np.array(L[T[0]]); print(ch,snr,f'TINT {ti}: loss {np.nanmean(L[ti]):.4f} diff {np.nanmean(d):+.4f} +/- {np.nanstd(d)/N**.5:.4f} carriers nulled {100*np.mean(F[ti]):.2f}%',flush=True)
