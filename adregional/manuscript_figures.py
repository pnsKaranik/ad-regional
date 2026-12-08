"""Figures 2-7 of the manuscript and Table S5."""
from .settings import CFG, COMPARISONS, CONTROL_LABEL, PB_FDR, RES, ad, os

import numpy as np, pandas as pd
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap, TwoSlopeNorm
from scipy import stats
from statsmodels.stats.multitest import multipletests
from itertools import combinations
from PIL import Image, ImageDraw, ImageFont
from matplotlib import font_manager

FIG = CFG["figures"]
TAGS = [c[0] for c in COMPARISONS]
REGIONS = {c[0]: (c[1], c[2]) for c in COMPARISONS}
LABEL = {c[0]: c[3] for c in COMPARISONS}


def compose_shap_panels():
    """Figure 5: the SHAP panels of FIG5_shap.png in the order and with the titles given in config.yaml."""
    Image.MAX_IMAGE_PIXELS = None
    im = Image.open(f"{RES}/FIG5_shap.png").convert("RGB"); W, H = im.size
    edges = [int(round(f * W)) for f in FIG["shap_panel_edges"]]
    panels = [im.crop((edges[i], 0, edges[i + 1], H)) for i in range(3)]; bar = im.crop((edges[3], 0, W, H))
    pad = int(FIG["shap_title_band"] * H)
    font = ImageFont.truetype(font_manager.findfont(font_manager.FontProperties(weight="bold")), int(pad * 0.55))
    out = Image.new("RGB", (W, H + pad // 2), "white"); x = 0
    for k in FIG["shap_panel_order"]:
        p = panels[k].copy(); ImageDraw.Draw(p).rectangle([0, 0, p.size[0], pad], fill="white")
        out.paste(p, (x, pad // 2)); d = ImageDraw.Draw(out); title = FIG["shap_titles"][k]
        d.text((x + p.size[0] / 2 - d.textlength(title, font=font) / 2 + 0.05 * p.size[0], pad // 3), title, font=font, fill="black")
        x += p.size[0]
    out.paste(bar, (x, pad // 2)); out.save(f"{RES}/FIG5_shap_panels.png")


def run():
    """Figures 2-4, 6 and 7 and Table S5 from the result tables; Figure 5 from FIG5_shap.png."""
    deg={t:pd.read_csv(f"{RES}/deg_{t}.csv") for t in TAGS}
    sig={t:d[d["significant"]] for t,d in deg.items()}

    # ---------- Figure 2 volcano (A PFC vs SFG, B PFC vs EC, C SFG vs EC)
    fig,axs=plt.subplots(1,3,figsize=(17.4,4.0))
    for ax,(L,t) in zip(axs,zip("ABC",FIG["volcano_order"])):
        d=deg[t].dropna(subset=["log2fc","padj"]).copy()
        d["y"]=np.minimum(-np.log10(d["padj"].clip(lower=1e-300)),300); d["x"]=d["log2fc"].clip(-5.4,5.4)
        up=d["significant"]&(d["log2fc"]>0); dn=d["significant"]&(d["log2fc"]<0)
        ax.scatter(d.x[~(up|dn)],d.y[~(up|dn)],s=9,c="#bdbdbd",lw=0,rasterized=True,label="Not significant")
        ax.scatter(d.x[dn],d.y[dn],s=14,c="#1fa3a8",lw=0,label="Downregulated")
        ax.scatter(d.x[up],d.y[up],s=14,c="#b01414",lw=0,label="Upregulated")
        ax.axvline(1.5,ls="--",c="#9a9a9a",lw=1); ax.axvline(-1.5,ls="--",c="#9a9a9a",lw=1); ax.axhline(3,ls="--",c="#9a9a9a",lw=1)
        for m,col,sgn in [(up,"#b01414",1),(dn,"#1fa3a8",-1)]:
            top=d[m].reindex(d[m]["log2fc"].abs().sort_values(ascending=False).index).head(FIG["volcano_labels"])
            for k,(_,r) in enumerate(top.iterrows()):
                ax.annotate(r["gene"],(r.x,r.y),xytext=(sgn*(1.6+0.75*(k%3)),318-14*(k//3)-9*(k%3)) if r.y>250 else (r.x+sgn*0.25,r.y+12),
                            fontsize=5.5,color=col,ha="center",va="center",bbox=dict(boxstyle="round,pad=0.2",fc="white",ec=col,lw=0.6),
                            arrowprops=dict(arrowstyle="-",color=col,lw=0.4),annotation_clip=False)
        ax.set_xlim(-5.6,5.6); ax.set_ylim(-8,335); ax.set_xticks([-5,0,5]); ax.set_yticks([0,100,200,300])
        ax.set_xlabel("log$_2$FC",fontsize=11); ax.set_ylabel("-log$_{10}$p-value",fontsize=11)
        for s in ["top","right"]: ax.spines[s].set_visible(False)
        ax.text(-0.02,1.04,L,transform=ax.transAxes,fontsize=14,fontweight="bold",ha="right")
    h,l=axs[0].get_legend_handles_labels(); o=[1,0,2]
    fig.legend([h[i] for i in o],[l[i] for i in o],loc="center right",frameon=False,fontsize=8,markerscale=1.3)
    fig.subplots_adjust(left=0.04,right=0.9,wspace=0.28,bottom=0.15,top=0.9); fig.savefig(f"{RES}/FIG2_volcano.png",dpi=300); plt.close()

    # ---------- Figure 3 UpSet
    names=[(t,FIG["upset_labels"][t]) for t in FIG["upset_order"]]
    S={t:set(sig[t]["gene"]) for t,_ in names}; allg=set().union(*S.values()); inter=[]
    for g in allg:
        inter.append(tuple(t for t,_ in names if g in S[t]))
    cnt=pd.Series(inter).value_counts()
    RED="#7a0c0c"
    fig=plt.figure(figsize=(13.2,6.95)); gs=fig.add_gridspec(2,2,width_ratios=[1,2.9],height_ratios=[2.6,1],hspace=0.0,wspace=0.62)
    ax=fig.add_subplot(gs[0,1]); x=np.arange(len(cnt)); ax.bar(x,cnt.values,color=RED,width=0.6)
    for i,v in enumerate(cnt.values): ax.text(i,v+max(cnt.values)*0.015,str(v),ha="center",fontsize=9,color=RED)
    ax.set_xlim(-0.6,len(cnt)-0.4); ax.set_xticks([]); ax.set_ylabel("Intersection Size",fontsize=13,fontweight="bold")
    for s in ["top","right"]: ax.spines[s].set_visible(False)
    am=fig.add_subplot(gs[1,1],sharex=ax)
    for j in range(3): am.axhspan(j-0.5,j+0.5,color="#f3f3f3" if j%2==0 else "white",zorder=0)
    for i,combo in enumerate(cnt.index):
        ys=[j for j,(t,_) in enumerate(reversed(names)) if t in combo]
        am.scatter([i]*3,[0,1,2],s=110,c="#e3e3e3",zorder=1); am.scatter([i]*len(ys),ys,s=110,c=RED,zorder=3)
        if len(ys)>1: am.plot([i,i],[min(ys),max(ys)],c=RED,lw=2.5,zorder=2)
    am.set_ylim(-0.5,2.5); am.set_yticks([0,1,2]); am.set_yticklabels([n for _,n in reversed(names)],fontsize=11); am.tick_params(length=0,labelbottom=False)
    for s in am.spines.values(): s.set_visible(False)
    al=fig.add_subplot(gs[1,0]); sizes=[len(S[t]) for t,_ in reversed(names)]
    al.barh([0,1,2],sizes,color=RED,height=0.55); al.invert_xaxis(); al.set_ylim(-0.5,2.5); al.set_yticks([])
    for s in ["top","left","right"]: al.spines[s].set_visible(False)
    al.set_xlabel("Significant DEGs",fontsize=11,fontweight="bold",labelpad=12)
    fig.savefig(f"{RES}/FIG3_upset.png",dpi=200,bbox_inches="tight",pad_inches=0.15); plt.close()

    # ---------- Figure 4 heatmaps
    cm=LinearSegmentedColormap.from_list("gwr",["#1a9641","#ffffff","#d7191c"])
    fig,axs=plt.subplots(1,3,figsize=(17.2,8.4))
    for ax,(L,t,ttl) in zip(axs,[(l,t,FIG["heatmap_titles"][t]) for l,t in zip("ABC",TAGS)]):
        s=sig[t]; s=s.reindex(s["log2fc"].abs().sort_values(ascending=False).index).head(FIG["top_genes"]).sort_values("log2fc")
        im=ax.imshow(s[["log2fc"]].values,aspect="auto",cmap=cm,vmin=-5,vmax=5)
        ax.set_yticks(range(len(s))); ax.set_yticklabels(s["gene"],fontsize=7.5); ax.yaxis.tick_right(); ax.set_xticks([]); ax.tick_params(length=0)
        ax.set_title(ttl,fontsize=10); ax.text(-0.03,1.0,L,transform=ax.transAxes,fontsize=22,fontweight="bold",ha="right",va="center")
        for sp in ax.spines.values(): sp.set_visible(False)
    fig.subplots_adjust(left=0.03,right=0.9,wspace=0.32,top=0.95,bottom=0.03)
    cax=fig.add_axes([0.955,0.42,0.008,0.16]); cb=fig.colorbar(im,cax=cax,ticks=[-5,0,5]); cax.set_title("log2FC",fontsize=9,fontweight="bold")
    fig.savefig(f"{RES}/FIG4_heatmap.png",dpi=200); plt.close()

    # ---------- categories from the interaction test
    U=pd.read_csv(f"{RES}/interaction_units.csv",index_col=0)
    cat={}
    for t in deg:
        rf,rs=REGIONS[t]
        I=pd.read_csv(f"{RES}/interaction_{t}.csv").set_index("gene")
        c=U[(U["diagnosis"]==CONTROL_LABEL)&U["region"].isin([rf,rs])]
        both=c.groupby("person")["region"].nunique(); pp=both.index[both==2]
        ps=[]
        for g in I.index:
            if len(pp)>=2:
                w=c[c["person"].isin(pp)].pivot_table(index="person",columns="region",values=g,aggfunc="mean").astype(float)
                ps.append(stats.ttest_rel(w[rf],w[rs]).pvalue)
            else:
                ps.append(stats.ttest_ind(c.loc[c.region==rf,g].astype(float),c.loc[c.region==rs,g].astype(float),equal_var=False).pvalue)
        I["control_p"]=ps; I["control_padj"]=multipletests(np.nan_to_num(I["control_p"],nan=1.0),method="fdr_bh")[1]
        same=np.sign(I["region_effect_AD"])==np.sign(I["region_effect_control"])
        I["category"]=np.where(I["significant"],"AD-specific",np.where((I["control_padj"]<PB_FDR)&same,"shared-regional","ambiguous"))
        cat[t]=I; print(t,I["category"].value_counts().to_dict()); I.to_csv(f"{RES}/Table_S5_{t}.csv")

    # ---------- Figure 6
    COL=FIG["scatter_colors"]
    fig=plt.figure(figsize=(13.2,13.5)); gs=fig.add_gridspec(3,2,width_ratios=[1.9,1],hspace=0.33,wspace=0.28)
    for r,(L,t,ttl) in enumerate([(l,t,LABEL[t]) for l,t in zip("ABC",TAGS)]):
        I=cat[t]; top=I.reindex(I["region_effect_AD"].abs().sort_values(ascending=False).index).head(FIG["top_genes"]).sort_values("region_effect_AD")
        v=max(3,np.ceil(np.abs(top[["region_effect_AD","region_effect_control"]].values).max()))
        sub=gs[r,0].subgridspec(3,1,height_ratios=[0.9,1.4,1.6]); ax=fig.add_subplot(sub[1])
        im=ax.imshow(top[["region_effect_AD","region_effect_control"]].T.values,aspect="auto",cmap="RdBu_r",vmin=-v,vmax=v)
        ax.set_yticks([0,1]); ax.set_yticklabels(["AD","Control"],fontsize=9); ax.set_ylabel("Diagnosis",fontsize=10)
        ax.set_xticks(range(len(top))); ax.set_xticklabels(top.index,rotation=45,ha="right",fontsize=6.5); ax.set_title(ttl,fontsize=10,pad=14)
        ax.set_xticks(np.arange(-.5,len(top)),minor=True); ax.set_yticks([-.5,.5,1.5],minor=True); ax.grid(which="minor",color="white",lw=1); ax.tick_params(which="both",length=0)
        for sp in ax.spines.values(): sp.set_visible(False)
        cax=ax.inset_axes([0.3,-1.05,0.4,0.11]); cb=fig.colorbar(im,cax=cax,orientation="horizontal"); cb.set_label("log$_2$FC",fontsize=8); cax.tick_params(labelsize=7)
        ax.text(-0.2,1.5,L,transform=ax.transAxes,fontsize=18,fontweight="bold")
        a2=fig.add_subplot(gs[r,1]); lim=max(4.5,np.ceil(np.abs(I[["region_effect_AD","region_effect_control"]].values).max()+0.5))
        a2.axvspan(-1,1,color="#f3ebe8",alpha=0.6,lw=0); a2.plot([-lim,lim],[-lim,lim],ls="--",c="#bbbbbb",lw=1); a2.axhline(0,c="#dddddd",lw=1); a2.axvline(0,c="#dddddd",lw=1)
        for k in ["shared-regional","ambiguous","AD-specific"]:
            m=I["category"]==k; a2.scatter(I.loc[m,"region_effect_control"],I.loc[m,"region_effect_AD"],s=14,c=COL[k],label=f"{k} (n={int(m.sum())})",lw=0,zorder=3)
        a2.set_xlim(-lim,lim); a2.set_ylim(-lim,lim); a2.set_xlabel("log$_2$FC in control (healthy)",fontsize=9); a2.set_ylabel("log$_2$FC in AD (disease)",fontsize=9)
        a2.set_title(f"{ttl} — AD vs control",fontsize=10); a2.legend(fontsize=7,loc="upper left",frameon=True)
        for s in ["top","right"]: a2.spines[s].set_visible(False)
    fig.savefig(f"{RES}/FIG6_AD_vs_control.png",dpi=200,bbox_inches="tight",pad_inches=0.15); plt.close()

    # ---------- Figure 7
    C7=FIG["category_colors"]
    fig=plt.figure(figsize=(11.2,7.9)); gs=fig.add_gridspec(2,3,height_ratios=[1,1.05],hspace=0.75,wspace=0.18)
    ax=fig.add_subplot(gs[0,:]); rows=[(t,LABEL[t]) for t in TAGS]
    for i,(t,lab) in enumerate(rows):
        vc=cat[t]["category"].value_counts(); n=len(cat[t]); left=0
        for k in ["AD-specific","shared-regional","ambiguous"]:
            c=int(vc.get(k,0)); w=100*c/n
            ax.barh(i,w,left=left,color=C7[k],height=0.62,label=(k+" (reported)" if k=="AD-specific" else k) if i==0 else None)
            if c: ax.text(left+w/2,i,f"{c}\n{w:.1f}%" if w>6 else f"{c}",ha="center",va="center",color="white",fontsize=9)
            left+=w
        ax.text(102,i,f"n = {n}",va="center",fontsize=9)
    ax.set_yticks(range(3)); ax.set_yticklabels([l for _,l in rows],fontsize=10); ax.invert_yaxis(); ax.set_xlim(0,100); ax.set_xticks([0,25,50,75,100])
    ax.set_xlabel("Share of AD-selected regional DEGs (%)",fontsize=10); ax.legend(ncol=3,frameon=False,loc="lower left",bbox_to_anchor=(0,1.02),fontsize=9)
    for s in ["top","right"]: ax.spines[s].set_visible(False)
    ax.text(0,1.32,"A  Reported classification of regional AD DEGs",transform=ax.transAxes,fontsize=11,fontweight="bold")
    genes=list(FIG["key_genes"])
    for j,(t,lab) in enumerate(rows):
        a=fig.add_subplot(gs[1,j]); I=cat[t]
        for y,g in enumerate(genes):
            if g in I.index:
                ad,ct=I.loc[g,"region_effect_AD"],I.loc[g,"region_effect_control"]
                a.plot([ct,ad],[y,y],c="#aab2bd",lw=1.6,zorder=1); a.scatter(ct,y,s=55,fc="white",ec="#444444",lw=1.2,zorder=3); a.scatter(ad,y,s=60,c=C7[I.loc[g,"category"]],zorder=4)
            else: a.plot([1.75,2.25],[y,y],c="#aaaaaa",lw=1)
        a.axvline(0,c="#888888",lw=1); a.set_xlim(-2,6); a.set_xticks([-2,0,2,4,6]); a.set_ylim(len(genes)-0.4,-0.6); a.grid(axis="x",color="#eeeeee")
        a.set_yticks(range(len(genes))); a.set_yticklabels(genes if j==0 else [],fontsize=10); a.set_title(lab,loc="left",fontsize=11); a.set_xlabel("Regional log₂ fold change",fontsize=10)
        for s in ["top","right"]: a.spines[s].set_visible(False)
        if j==0: a.text(0,1.2,"B  Key-gene regional effects in AD and controls",transform=a.transAxes,fontsize=11,fontweight="bold")
    from matplotlib.lines import Line2D
    H=[Line2D([],[],marker="o",ls="",mfc=C7[k],mec=C7[k],ms=7,label=f"AD ({k})") for k in C7]+[Line2D([],[],marker="o",ls="",mfc="white",mec="#444444",ms=7,label="Control")]
    fig.legend(handles=H,ncol=4,frameon=False,loc="lower center",fontsize=9,bbox_to_anchor=(0.5,-0.01))
    fig.savefig(f"{RES}/FIG7_classification.png",dpi=300,bbox_inches="tight",pad_inches=0.15); plt.close()
    if os.path.exists(f"{RES}/FIG5_shap.png"):
        compose_shap_panels()
    print("manuscript figures saved")
