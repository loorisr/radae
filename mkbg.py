
import sys,os; sys.path.insert(0,'.'); sys.argv=['x','none']
exec(open('../samples.py').read().split("for l in langs:")[0])
rng=np.random.default_rng(1); B=[]
for l in ALL:
    for u in utts(l)[:12]:
        x=u[3]; n=4000; e=[np.mean(x[i:i+n]**2) for i in range(0,len(x)-n,1000)]; s=x[1000*int(np.argmin(e)):][:n]; w=np.hanning(n); y=np.zeros(7*16000,np.float32)
        for i in range(0,len(y)-n,n//2): y[i:i+n]+=(s[::-1] if rng.random()<.5 else s)*w
        B.append(feats(y,O+'/dbg_bg')[50:650,:20])
np.save('../bg.npy',np.stack(B)); print(len(B),'backgrounds, level dBFS of the last',10*np.log10(np.mean(y**2)))
for e in('.s16','.f32'): os.remove(O+'/dbg_bg'+e)
