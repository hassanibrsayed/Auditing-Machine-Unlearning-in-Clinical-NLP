import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt, numpy as np
plt.rcParams.update({"font.size":9,"font.family":"DejaVu Sans"})
meth=["Gradient ascent","Influence functions\n(corrected)","SISA"]
clin=[0.230,0.339,0.524]; bio=[0.161,0.171,0.429]
x=np.arange(3); w=0.36
fig,ax=plt.subplots(figsize=(6.2,4.0),dpi=200)
b1=ax.bar(x-w/2,clin,w,label="ClinicalBERT (n = 8)",color="#4C72B0"); b2=ax.bar(x+w/2,bio,w,label="BioBERT (n = 14)",color="#DD8452")
for b in list(b1)+list(b2): ax.text(b.get_x()+b.get_width()/2,b.get_height()+0.015,f"{b.get_height():.3f}",ha="center",fontsize=8)
ax.axhline(32/62,color="black",ls="--",lw=1,label="Chance (0.516)")
ax.set_xticks(x); ax.set_xticklabels(meth); ax.set_ylabel("Mean normalized leak rank"); ax.set_ylim(0,0.7)
ax.legend(fontsize=8,frameon=False,loc="upper left"); ax.spines[['top','right']].set_visible(False); fig.tight_layout(); fig.savefig("v12_fig9.png"); plt.close(fig)
