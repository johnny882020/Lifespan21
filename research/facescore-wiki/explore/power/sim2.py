import numpy as np, pandas as pd, warnings; warnings.filterwarnings("ignore")
from lifelines import CoxPHFitter
rng=np.random.default_rng(2)
def gen(n,ev,hc,hf,horizon=9,shared=0.5):
    age=rng.normal(45,15,n); u=rng.normal(size=n)
    lp=np.log(2.0)*(age-45)/10+shared*u
    a=np.log(hc)/shared; b=np.log(hf)/shared
    s1=a*u+np.sqrt(1-a*a)*rng.normal(size=n); s2=b*u+np.sqrt(1-b*b)*rng.normal(size=n)
    T=rng.exponential(1/np.exp(lp)); T=T/np.quantile(T,ev/n)*horizon
    e=(T<=horizon).astype(int); T=np.minimum(T,horizon)
    return pd.DataFrame(dict(T=T,E=e,age=(age-45)/10,s1=s1,s2=s2))
def power(n,ev,hc,hf,R=200):
    rej=0; rej_any=0
    for _ in range(R):
        d=gen(n,ev,hc,hf)
        full=CoxPHFitter().fit(d,"T","E"); red=CoxPHFitter().fit(d.drop(columns="s1"),"T","E")
        lr=2*(full.log_likelihood_-red.log_likelihood_); rej+= lr>3.84
    return rej/R
for hc,hf in [(1.34,1.15),(1.34,1.25),(1.25,1.15)]:
    print("WIKI LR(CLIP | age,FS) power", hc,hf, power(9800,255,hc,hf))
