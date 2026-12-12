import sys,torch,numpy as np
sys.path[:0]=['/workspace/RL-TDP/20261212']
from pathlib import Path
from oneshot_probe import load,features
from g_probe import CELLS,auc,DEV
fr,G=load(Path('/workspace/gga/runs/20261212_071700_local_agents_drex_g_rec_agent/asteroid_capitalist'),Path('/workspace/gdata/base3'))
X,_,_=features(G,fr); X=X['x_head']
rew=[k for k,f in enumerate(fr) if f['rewarded']]
C=torch.tensor(CELLS,device=DEV)
a_cell,a_en=[],[]
for m in rew:
    c=C[fr[m]['choice_ci']]; key=X[m,fr[m]['choice_ci']].float()
    q=[j for j in range(len(fr)) if abs(fr[j]['i']-fr[m]['i'])>=10][::3]
    sim=X[q].float()@key
    ycell=((C-c).abs().max(1).values<=1)
    for r,j in enumerate(q):
        a_cell.append(auc(sim[r],ycell))
        y=torch.tensor(fr[j]['near1'],device=DEV)
        if 0<int(y.sum())<195: a_en.append(auc(sim[r],y))
print('one memory, x_head: within-frame AUC for "cell within 1 of the memory cell"',round(np.mean(a_cell),3),'| for near enemy',round(np.mean(a_en),3))
