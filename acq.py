# acquisition statistics: false lock rate (wrong timing or carrier) and time, for several TALIGN
import sys; sys.path.insert(0,'.')
import numpy as np, torch
from radae.channel import HFChannel
from radae.model_v3 import load_model
from radae_v3 import RADEv3Receiver, RADEv3Transmitter
torch.set_num_threads(1); M,ch,snr,N=sys.argv[1],sys.argv[2],float(sys.argv[3]),int(sys.argv[4]); TA=[float(x) for x in sys.argv[5:]]
X=np.load('../dev.npy',mmap_mode='r'); rng=np.random.default_rng(5); SEC=5; BG=np.load('../bg.npy') if M.endswith('#') else None; M=M.rstrip('#'); res={t:[] for t in TA}; R={}
for t in TA: R[t]=load_model(M)
mt=load_model(M)
for s in range(N):
    i=int(rng.integers(0,len(X)-SEC*100)); f=torch.from_numpy(np.concatenate([X[i:i+SEC*100,:20],np.sign(rng.standard_normal())*np.ones((SEC*100,1))],1).astype(np.float32))
    
    if BG is not None: f[:,:20]=torch.from_numpy(BG[s%len(BG)][:SEC*100])
    t=RADEv3Transmitter(mt); x=np.concatenate([t.transmit_frame(f[None,j:j+4]) for j in range(0,SEC*100,4)]); P=np.mean(abs(x)**2)
    pre=int(rng.integers(3000,5000)); fo=float(rng.uniform(-60,60)); x=np.concatenate([np.zeros(pre),x]); x=x*np.exp(2j*np.pi*fo*np.arange(len(x))/8000)
    torch.manual_seed(s); r=HFChannel(8000,ch,timing_jitter=0,foff_max=0,gain_dB=(0,0))(torch.tensor(x,dtype=torch.complex64)[None],torch.tensor([snr-10*np.log10(P)]))[0].numpy()
    for ta in TA:
        rx=RADEv3Receiver(R[ta]); rx.TALIGN=ta; n=0; g=None
        while n+rx.nin<=len(r):
            k=rx.nin; d0=rx.count; rx.process(r[n:n+k]); n+=k
            if rx.state=='sync': g=(rx.delta_hat+n)%320; break
        res[ta].append((np.nan,)*3 if g is None else ((n-pre)/8000,((g-pre+160)%320)-160,rx.freq_offset-fo))
for ta in TA:
    a=np.array(res[ta]); ok=~np.isnan(a[:,0]); ref=np.angle(np.mean(np.exp(2j*np.pi*a[ok,1]/320)))*320/(2*np.pi); dt=(a[ok,1]-ref+160)%320-160; bad=(abs(dt)>40)|(abs(a[ok,2])>14)
    print('silence' if BG is not None else 'speech',f'{ch} {snr:3.0f} TALIGN {ta}: no sync in {SEC}s {np.sum(~ok)}/{N} bad lock {bad.sum()} (timing {np.sum(abs(dt)>40)}) time mean {np.mean(a[ok,0]):.2f} med {np.median(a[ok,0]):.2f} p95 {np.percentile(a[ok,0],95):.2f}',dt[abs(dt)>40][:8].astype(int),flush=True)
