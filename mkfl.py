
import sys,os; sys.path.insert(0,'.'); sys.argv=['x','none']
exec(open('../samples.py').read().split("for l in langs:")[0])
Y=[]
for i in range(8):
    for l in ALL: u=[x for x in utts(l) if len(x[3])>16000*5.6][i]; Y.append(feats(u[3][:16000*5+8000],O+'/dbg_fl')[:500,:20])
np.save('../fleurs.npy',np.stack(Y)); print(len(Y),Y[0].shape)
