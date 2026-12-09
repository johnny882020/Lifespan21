import numpy as np
from sklearn.metrics import roc_auc_score
from scipy.stats import norm
rng=np.random.default_rng(3)
def d_from_auc(a): return np.sqrt(2)*norm.ppf(a)
def power_auc(n,p,a1,a2,rho=0.5,R=400,B=200):
    d1,d2=d_from_auc(a1),d_from_auc(a2); hits=0
    for _ in range(R):
        y=rng.random(n)<p; z=rng.multivariate_normal([0,0],[[1,rho],[rho,1]],n)
        s1=z[:,0]+d1*y; s2=z[:,1]+d2*y
        diffs=[]
        for _ in range(B):
            i=rng.integers(0,n,n)
            if y[i].sum()<2: continue
            diffs.append(roc_auc_score(y[i],s1[i])-roc_auc_score(y[i],s2[i]))
        lo,hi=np.percentile(diffs,[2.5,97.5]); hits+= lo>0 or hi<0
    return hits/R
def power_signal(n,p,a,R=400,B=200):
    d=d_from_auc(a);hits=0
    for _ in range(R):
        y=rng.random(n)<p; s=rng.normal(size=n)+d*y
        aucs=[roc_auc_score(y[i],s[i]) for i in (rng.integers(0,n,n) for _ in range(B))]
        hits+= np.percentile(aucs,2.5)>0.5
    return hits/R
for n in (1500,3000,6000):
    print(n,"events~",int(n*0.07),"AUC0.65 vs .5 power",power_signal(n,0.07,0.65,R=200,B=100),
          "| dAUC .05 (0.75 vs 0.70) power",power_auc(n,0.07,0.75,0.70,R=150,B=150))
