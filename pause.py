# 3 s of speech, 20 s without speech, 3 s of speech: does the receiver stay in sync, and decode what follows
import sys; sys.path.insert(0,'.'); import importlib.util as iu
import numpy as np, torch
from radae import distortion_loss
from radae.channel import HFChannel
from radae.model_v3 import load_model
from radae_v3 import RADEv3Receiver, RADEv3Transmitter
if len(sys.argv)>4: sp=iu.spec_from_file_location('r1',sys.argv[4]); mo=iu.module_from_spec(sp); sp.loader.exec_module(mo); RADEv3Receiver=mo.RADEv3Receiver
torch.set_num_threads(1); ch,snr,N=sys.argv[1],float(sys.argv[2]),int(sys.argv[3]); BG=np.load('../bg.npy'); X=np.load('../dev.npy',mmap_mode='r'); rng=np.random.default_rng(4); mt,mr=load_model('v3/model.pth'),load_model('v3/model.pth'); acq=[];te=[];DT=164;V=sys.argv[4] if len(sys.argv)>4 else 'new';ls=[];ends=0
for s in range(N):
    i,j=rng.integers(0,len(X)-400,2); b=BG[int(rng.integers(96))]; f=np.concatenate([X[i:i+300,:20],b[:600],b[:600],b[:600],b[:200],X[j:j+300,:20]]); f=torch.from_numpy(np.concatenate([f,-np.ones((len(f),1))],1).astype(np.float32)); t=RADEv3Transmitter(mt); x=np.concatenate([np.zeros(3000)]+[t.transmit_frame(f[None,q:q+4]) for q in range(0,len(f),4)]); P=np.mean(abs(x)**2)
    torch.manual_seed(s); r=HFChannel(8000,ch,timing_jitter=0,foff_max=0,gain_dB=(0,0))(torch.tensor(x*np.exp(2j*np.pi*15*np.arange(len(x))/8000),dtype=torch.complex64)[None],torch.tensor([snr-10*np.log10(P)]))[0].numpy(); R=RADEv3Receiver(mr); n=0; o=[]; e=None
    while n+R.nin<=len(r):
        k=R.nin; h=R.process(r[n:n+k]); n+=k
        if h is not None: o.append(h[:,:20])
        if n>=3000+80*2300 and e is None: e=(((R.delta_hat+n-3000-DT+160)%320)-160,R.freq_offset-15)
    te.append(e); acq.append(R.n_acq); ends+=R.state!='sync'; h=torch.from_numpy(np.concatenate(o)[-250:-30].copy()); ls.append(min(float(distortion_loss(f[None,q:q+len(h),:20],h[None])) for q in range(len(f)-300,len(f)-len(h)+1)))
print(ch,snr,f'acquisitions per over {np.mean(acq):.2f} (max {max(acq)}), not in sync at the end {ends}/{N}, loss after the pause mean {np.mean(ls):.3f} max {max(ls):.3f}')
print('   worst:',' '.join(f'loss {a:.2f} timing {b[0]:+.0f} freq {b[1]:+.1f};' for a,b in sorted(zip(ls,te),key=lambda q:-q[0])[:5]), 'median |timing| %.0f'%np.median([abs(b[0]) for b in te]))
