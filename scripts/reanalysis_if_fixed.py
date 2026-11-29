import pandas as pd, numpy as np
from scipy import stats
from itertools import combinations
rng=np.random.default_rng(0)
df=pd.read_csv('../results/scaleup_progress_final_100.csv')
fx=pd.read_csv('../results/if_fixed_results.csv')
def parse(s): return int(s.split('/')[0])
m=df.assign(ga_r=df.ga_leak_rank.map(parse),sisa_r=df.sisa_leak_rank.map(parse),old_if_r=df.if_leak_rank.map(parse)).merge(fx,on='doc_id',suffixes=('','_fx'))
print(len(m),"merged; tier match",(m.tier==m.tier_fx).all() if 'tier_fx' in m else '')
n=31; ch=(n+1)/(2*n)
def boot(x,B=10000):
    x=np.asarray(x);i=rng.integers(0,len(x),(B,len(x)));return np.percentile(x[i].mean(1),[2.5,97.5])
R={'GA':m.ga_r.values,'IF-fixed':m.leak_rank.values,'IF-old':m.old_if_r.values,'SISA':m.sisa_r.values}
for k,r in R.items():
    nr=r/n;auc=1-(r-1)/(n-1);p=stats.wilcoxon(nr-ch).pvalue
    print(f"{k:9s} normrank={nr.mean():.3f} AUC={auc.mean():.3f} CI{boot(auc).round(3)} top1={(r==1).mean():.2f} top3={(r<=3).mean():.2f} p_vs_chance={p:.2g}")
M=np.c_[R['GA'],R['IF-fixed'],R['SISA']]/n
print("Friedman",stats.friedmanchisquare(*M.T))
nm=['GA','IF','SISA'];pw=[(a,b,stats.wilcoxon(M[:,i],M[:,j]).pvalue,np.median(M[:,i]-M[:,j])) for (i,a),(j,b) in combinations(list(enumerate(nm)),2)]
o=np.argsort([x[2] for x in pw]);prev=0;adj={}
for k,i in enumerate(o):prev=max(prev,min(1,(3-k)*pw[i][2]));adj[i]=prev
for i,x in enumerate(pw):print(x[0],x[1],f"raw={x[2]:.3g} holm={adj[i]:.3g} meddiff={x[3]:+.3f}")
d=m.exposure-m.gold_exposure;print("IF exposure vs gold",d.mean().round(3),boot(d).round(3),stats.wilcoxon(d).pvalue)
r=m.f1/m.baseline_f1;print("F1 retention",r.mean().round(3),boot(r).round(3))
print("eta counts",m.eta.value_counts().to_dict())
print("loss ratio after/before median",(m.forget_loss_after/m.forget_loss_before).median())
print("by tier normrank",m.groupby('tier').leak_rank.mean().div(n).round(3).to_dict())
print("secs mean",m.secs.mean())
