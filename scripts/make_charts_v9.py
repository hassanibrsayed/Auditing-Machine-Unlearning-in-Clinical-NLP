import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt, numpy as np, pandas as pd
plt.rcParams.update({"font.size":9,"font.family":"DejaVu Sans"})
U='../results/'
df=pd.read_csv(U+'scaleup_progress_final_100.csv'); fx=pd.read_csv(U+'if_fixed_results.csv'); lc=pd.read_csv(U+'leak_controls.csv'); kd=pd.read_csv(U+'kd_subset_results.csv')
m=df.merge(fx,on='doc_id',suffixes=('','_fx')); n=31; chance=(n+1)/(2*n)
pf=lambda s:int(s.split('/')[0])/n
ga=m.ga_leak_rank.map(pf); sisa=m.sisa_leak_rank.map(pf); ifr=m.leak_rank/n
def ctrl(name): return lc[lc.control==name].leak_rank/lc[lc.control==name].n
cols=["#4C72B0","#55A868","#C44E52","#8172B2"]
# Fig 5: F1 by tier
tiers=["high","moderate","low"]; lab=["High","Moderate","Low"]
d={"Baseline":m.groupby('tier').baseline_f1.mean(),"SISA (post)":m.groupby('tier').sisa_post_f1.mean(),"Gradient ascent":m.groupby('tier').gradient_ascent_f1.mean(),"Influence functions (corrected)":m.groupby('tier').f1.mean()}
fig,ax=plt.subplots(figsize=(5,3),dpi=200); x=np.arange(3); w=0.2
for i,(k,v) in enumerate(d.items()): ax.bar(x+(i-1.5)*w,[v[t] for t in tiers],w,label=k,color=cols[i])
ax.set_xticks(x); ax.set_xticklabels(lab); ax.set_xlabel("Canary salience tier"); ax.set_ylabel("Mean entity-level F1"); ax.set_ylim(0,0.62)
ax.legend(fontsize=6.5,ncol=2,loc="upper center",frameon=False); ax.spines[['top','right']].set_visible(False); fig.tight_layout(); fig.savefig("v9_fig5.png"); plt.close(fig)
# Fig 6: exposure by tier
conds=[("Baseline",'baseline_exposure'),("SISA (pre)",'sisa_pre_exposure'),("SISA (post)",'sisa_post_exposure'),("Gradient ascent",'gradient_ascent_exposure'),("Influence functions (corrected)",'exposure'),("Gold standard",'gold_exposure')]
cc=["#4C72B0","#DD8452","#55A868","#C44E52","#8172B2","#937860"]
fig,ax=plt.subplots(figsize=(5.4,2.34),dpi=200); w=0.8/6
for i,(k,c) in enumerate(conds): ax.bar(x+(i-2.5)*w,[m.groupby('tier')[c].mean()[t] for t in tiers],w,label=k,color=cc[i])
ax.set_xticks(x); ax.set_xticklabels(lab); ax.set_xlabel("Canary salience tier"); ax.set_ylabel("Mean exposure (bits)"); ax.set_ylim(0,3.1)
ax.legend(fontsize=5.5,ncol=3,loc="upper center",frameon=False); ax.spines[['top','right']].set_visible(False); fig.tight_layout(); fig.savefig("v9_fig6.png"); plt.close(fig)
# Fig 7: mean normalized rank incl. controls
items=[("Gradient ascent\n(real)",ga,"#C44E52"),("Influence fn.\n(real)",ifr,"#DD8452"),("SISA\n(real)",sisa,"#55A868"),("Placebo\nGA",ctrl('placebo_GA'),"#E8A0A0"),("Placebo\nIF",ctrl('placebo_IF'),"#EBC09A"),("Ordinary\nfine-tune",ctrl('ordinary_finetune'),"#9A9A9A"),("KD\n(n=15)",kd.leak_rank/kd.n,"#8172B2")]
fig,ax=plt.subplots(figsize=(6.4,4.1),dpi=200)
mu=[v.mean() for _,v,_ in items]; se=[v.std()/np.sqrt(len(v)) for _,v,_ in items]
ax.bar(range(len(items)),mu,yerr=[1.96*s for s in se],color=[c for *_,c in items],width=0.6,capsize=3)
ax.axhline(chance,color="black",ls="--",lw=1,label=f"Chance ({chance:.3f})")
for i,v in enumerate(mu): ax.text(i,v+0.065,f"{v:.3f}",ha="center",fontsize=7.5)
ax.set_xticks(range(len(items))); ax.set_xticklabels([a for a,*_ in items],fontsize=7); ax.set_ylabel("Mean normalized leak rank (lower = more detectable)"); ax.set_ylim(0,0.75)
ax.legend(fontsize=7,frameon=False,loc="upper left"); ax.spines[['top','right']].set_visible(False); fig.tight_layout(); fig.savefig("v9_fig7.png"); plt.close(fig)
# Fig 8: boxplot
bd=[ga,ifr,sisa,ctrl('placebo_GA'),ctrl('placebo_IF'),ctrl('ordinary_finetune')]
fig,ax=plt.subplots(figsize=(6.2,4.4),dpi=200)
bp=ax.boxplot(bd,patch_artist=True,widths=0.5,showmeans=True,meanprops={"marker":"D","markerfacecolor":"white","markeredgecolor":"black","markersize":4})
for p,c in zip(bp['boxes'],["#C44E52","#DD8452","#55A868","#E8A0A0","#EBC09A","#9A9A9A"]): p.set_facecolor(c); p.set_alpha(0.75)
ax.axhline(chance,color="black",ls="--",lw=1,label=f"Chance ({chance:.3f})"); ax.set_xticklabels(["GA\n(real)","IF\n(real)","SISA\n(real)","Placebo\nGA","Placebo\nIF","Ordinary\nfine-tune"],fontsize=7.5)
ax.set_ylabel("Normalized leak rank"); ax.legend(fontsize=7,frameon=False,loc="upper left"); ax.spines[['top','right']].set_visible(False); fig.tight_layout(); fig.savefig("v9_fig8.png"); plt.close(fig)
