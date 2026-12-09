import numpy as np
from lifelines.utils import concordance_index
rng=np.random.default_rng(1)
def harrell(t,e,risk): return concordance_index(t,-risk,e)
def sim_wiki(n=9800,target_events=255,hr_clip=1.34,hr_fs=1.15,rho=0.4,R=300):
    # age effect: HR per 10y ~ 2.0 ; age mean 45 sd 15
    out=[]
    for r in range(R):
        age=rng.normal(45,15,n); z=rng.multivariate_normal([0,0],[[1,rho],[rho,1]],n)
        # true linear predictor: independent contributions, approx (scores partly share signal)
        lp=np.log(2.0)*(age-45)/10+np.log(hr_clip)*z[:,0]+np.log(hr_fs)*z[:,1]*0  # placeholder
        # make each score's adjusted HR ~ target: lp uses a latent u; scores = noisy proxies
        u=rng.normal(size=n)
        lp=np.log(2.0)*(age-45)/10+0.5*u
        # choose loadings so marginal adjusted HR/SD ~ targets
        a=np.log(hr_clip)/0.5; b=np.log(hr_fs)/0.5
        s1=a*u+np.sqrt(max(1-a*a,1e-6))*rng.normal(size=n)
        s2=b*u+np.sqrt(max(1-b*b,1e-6))*rng.normal(size=n)
        lam=np.exp(lp); T=rng.exponential(1/lam)
        # scale baseline so events within 9y ~ target
        q=np.quantile(T,target_events/n); T=T/q*9
        e=(T<=9).astype(int); T=np.minimum(T,9)
        base=(age-45)/10*np.log(2.0)
        # combine: use oracle-ish linear combos (fit cost ignored)
        c1=harrell(T,e,base+np.log(hr_clip)*s1); c2=harrell(T,e,base+np.log(hr_fs)*s2); c0=harrell(T,e,base)
        out.append((c1-c2,c1-c0,c2-c0))
    o=np.array(out); return o.mean(0),o.std(0)
for hc,hf in [(1.34,1.15),(1.34,1.25),(1.25,1.15),(1.20,1.20)]:
    m,s=sim_wiki(hr_clip=hc,hr_fs=hf)
    print(f"WIKI clip{hc} fs{hf}: dC(clip-fs) {m[0]:.4f} sd {s[0]:.4f} power~{np.mean(1):.0f}", f"z={m[0]/s[0]:.2f}", f"| dC clip {m[1]:.4f}±{s[1]:.4f} fs {m[2]:.4f}±{s[2]:.4f}")
