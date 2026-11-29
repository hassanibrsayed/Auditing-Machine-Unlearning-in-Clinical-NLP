import pandas as pd,numpy as np
from scipy import stats
rng=np.random.default_rng(0)
c=pd.read_csv('../results/leak_controls.csv');n=31;ch=(n+1)/(2*n)
def boot(x):
    x=np.asarray(x);i=rng.integers(0,len(x),(10000,len(x)));return np.percentile(x[i].mean(1),[2.5,97.5])
real=pd.read_csv('../results/scaleup_progress_final_100.csv')
real['GA']=real.ga_leak_rank.str.split('/').str[0].astype(int)
fx=pd.read_csv('../results/if_fixed_results.csv')
R={'real GA':real.GA.values,'real IF(fixed)':fx.leak_rank.values}
for k,g in c.groupby('control'):R[k]=g.leak_rank.values
for k,r in R.items():
    a=1-(r-1)/(n-1);print(f"{k:18s} n={len(r)} normrank={np.mean(r/n):.3f} AUC={a.mean():.3f} CI{boot(a).round(3)} top1={(r==1).mean():.2f} top3={(r<=3).mean():.2f}")
for a,b in [('real GA','placebo_GA'),('real IF(fixed)','placebo_IF')]:
    print(a,'vs',b,'MWU p=',stats.mannwhitneyu(R[a],R[b]).pvalue)
print('real GA vs ordinary_finetune p=',stats.mannwhitneyu(R['real GA'],R['ordinary_finetune']).pvalue)
