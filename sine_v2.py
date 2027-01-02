import sys,os,subprocess; sys.path.insert(0,'.')
import numpy as np, torch
from radae import distortion_loss
from radae.channel import HFChannel
V2='250725/checkpoints/checkpoint_epoch_200.pth'; PY=sys.executable; o='../fin/j/v2sine'; os.makedirs(o,exist_ok=True)
q=lambda a: subprocess.run(a,stdout=subprocess.DEVNULL,stderr=subprocess.DEVNULL)
f=np.fromfile('../t2/f.f32',np.float32).reshape(-1,36)[:1500]; f.tofile(o+'/f.f32'); q([PY,'tx2.py',V2,o+'/f.f32',o+'/t.c64']); x=np.fromfile(o+'/t.c64',np.complex64); P=np.mean(abs(x)**2); x=x/np.sqrt(P)*np.sqrt(float(sys.argv[1])); n=np.arange(len(x)+8000); y=np.zeros(len(n),complex); y[4000:4000+len(x)]=x; y*=np.exp(2j*np.pi*10*n/8000)
for ch,snr,fr in(('mpp',6,1500),('mpp',6,1400),('awgn',3,1500),('mpg',6,1600)):
  for A in(.15,.3,.5,1.):
    torch.manual_seed(0); r=HFChannel(8000,ch,timing_jitter=0,foff_max=0,gain_dB=(0,0))(torch.tensor(y+A*np.exp(2j*np.pi*fr*n/8000),dtype=torch.complex64)[None],torch.tensor([snr-10*np.log10(float(sys.argv[1]))]))[0].numpy()
    fn=f'{o}/r{ch}{fr}{A}'; r[:4000+len(x)].astype(np.complex64).tofile(fn); q([PY,'rx2.py',V2,'250725a_ml_sync',fn,fn+'.f32','--agc','--quiet'])
    h=np.fromfile(fn+'.f32',np.float32).reshape(-1,36)[:,:20] if os.path.exists(fn+'.f32') else np.zeros((0,20),np.float32); F=torch.from_numpy(f[:,:20].copy()); L=[]
    for i in range(50,len(h)-99,100): L.append(float(distortion_loss(F.unfold(0,100,1).transpose(1,2),torch.from_numpy(h[i:i+100].copy())[None].expand(len(F)-99,-1,-1)).min()))
    print('V2',ch,fr,'amp',A,'loss %.3f'%(np.mean(L) if L else np.nan),'decoded %d%%'%(100*len(h)/len(f)))
