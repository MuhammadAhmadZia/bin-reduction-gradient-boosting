import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch
plt.rcParams.update({"font.family":"DejaVu Sans","font.size":9})

C_DATA="#E8F5E9"; B_DATA="#2E7D32"
C_FEAT="#E1F5FE"; B_FEAT="#0277BD"
C_CV="#E3F2FD";   B_CV="#1565C0"
C_MOD="#F3E5F5";  B_MOD="#6A1B9A"
C_XLIB="#FFF3E0"; B_XLIB="#E65100"
C_TRK="#FFEBEE";  B_TRK="#C62828"
C_EVAL="#E0F2F1"; B_EVAL="#00695C"
C_OUT="#ECEFF1";  B_OUT="#37474F"
AR=dict(arrowstyle="-|>",mutation_scale=13,color="#37474F",linewidth=1.2)
DA=dict(arrowstyle="-|>",mutation_scale=13,color="#C62828",linewidth=1.1,linestyle=(0,(4,2)))

fig,ax=plt.subplots(figsize=(12,15)); ax.set_xlim(0,100); ax.set_ylim(0,100); ax.axis("off")

def box(x,y,w,h,txt,fc,ec,title=None,ts=10,bs=8.3):
    ax.add_patch(FancyBboxPatch((x,y),w,h,boxstyle="round,pad=0.3,rounding_size=0.6",
                                linewidth=1.4,facecolor=fc,edgecolor=ec))
    if title:
        ax.text(x+w/2,y+h-1.5,title,ha="center",va="center",fontsize=ts,fontweight="bold",color=ec)
        ax.text(x+w/2,y+h/2-0.9,txt,ha="center",va="center",fontsize=bs,color="#212121")
    else:
        ax.text(x+w/2,y+h/2,txt,ha="center",va="center",fontsize=bs,color="#212121")
def arr(x1,y1,x2,y2,d=False): ax.add_patch(FancyArrowPatch((x1,y1),(x2,y2),**(DA if d else AR)))
def stage(y,t): ax.text(1.0,y,t,ha="left",va="center",fontsize=9.5,fontweight="bold",color="#37474F")

ax.text(50,97.8,"Methodology Pipeline: Feature Bin Reduction for Sustainable Gradient Boosting",
        ha="center",fontsize=12.5,fontweight="bold",color="#1B5E20")
ax.text(50,95.6,"Drug-Review Rating Prediction across CatBoost, LightGBM, and XGBoost",
        ha="center",fontsize=10.5,color="#37474F")

stage(90.5,"Stage 1\nData")
box(21,86,26,6.5,"UCI, 50,000 reviews\nrating 1-10",C_DATA,B_DATA,title="Drugs.com")
box(53,86,26,6.5,"Kaggle, 50,000 reviews\nsatisfaction 1-5",C_DATA,B_DATA,title="WebMD")
arr(34,86,34,80.5); arr(66,86,66,80.5)

stage(77,"Stage 2\nFeatures")
box(14,74,72,5.5,"MiniLM sentence embedding (384)  +  text statistics (8)  +  sentiment (1)  +  tabular (2)\n"
                 "= 395 dense continuous features per review",C_FEAT,B_FEAT,bs=8.4)

stage(69,"Stage 3\nCV")
arr(50,74,50,68.2)
box(26,63,48,5,"5-fold cross-validation, shared splits, fixed seed\nscaler fit on train fold only; embeddings precomputed",C_CV,B_CV,bs=8.2)

stage(56.5,"Stage 4\nPrimary Case Study")
arr(50,63,50,57.5)
box(12,50,50,7,"Ridge  |  CatBoost (default)  |  CatBoost 64 / 128 / 255 bins\n"
               "identical hyperparameters; bin count is the only variable",
    C_MOD,B_MOD,title="CatBoost Bin-Count Analysis",ts=9.5,bs=8.2)
box(66,50,22,7,"LightGBM & XGBoost\nat default bins\nand at 64 bins\n(same features, folds)",
    C_XLIB,B_XLIB,title="Cross-Library Test",ts=9,bs=7.8)
arr(50,63,74,57.5)

stage(43,"Stage 5\nTrain + Track")
box(12,39,50,5.5,"per fold: fit, record train/test R2, RMSE, MAE, wall-clock time",C_CV,B_CV,bs=8.2)
box(66,39,22,5.5,"wraps every fit;\nCPU/RAM power,\nregion carbon intensity",C_TRK,B_TRK,title="CodeCarbon",ts=9,bs=7.6)
arr(37,50,37,44.7); arr(77,50,57,44.7)
arr(62,41.7,66,41.7,d=True); arr(66,41.7,62,41.7,d=True)

stage(32,"Stage 6\nEvaluation")
box(10,27,38,6,"mean +- SD and 95% CI across folds\nfor accuracy, time, and emissions",C_EVAL,B_EVAL,title="Aggregation",ts=9.5,bs=8)
box(53,27,37,6,"TOST equivalence (+-0.01 R2)\npaired t-test / Wilcoxon (supplementary)",C_EVAL,B_EVAL,title="Equivalence Testing",ts=9.5,bs=8)
arr(37,39,29,33.3); arr(60,39,71,33.3)

stage(19,"Stage 7\nOutputs")
box(10,13,80,6.5,"CatBoost: accuracy equivalence (TOST) with ~48% time and CO2 reduction at 64 bins\n"
                 "Cross-library: 25-60% savings in LightGBM and XGBoost with no accuracy loss  |  SHAP interpretability",
    C_OUT,B_OUT,title="Reported Findings",ts=9.5,bs=8)
arr(29,27,40,19.8); arr(71,27,62,19.8)

leg=[("Data",C_DATA,B_DATA),("Features",C_FEAT,B_FEAT),("CV / Training",C_CV,B_CV),
     ("CatBoost study",C_MOD,B_MOD),("Cross-library",C_XLIB,B_XLIB),
     ("Carbon tracking",C_TRK,B_TRK),("Evaluation",C_EVAL,B_EVAL),("Outputs",C_OUT,B_OUT)]
for i,(lbl,fc,ec) in enumerate(leg):
    x=4+i*12
    ax.add_patch(FancyBboxPatch((x,5),2.1,1.5,boxstyle="round,pad=0.1,rounding_size=0.25",
                                linewidth=1.0,facecolor=fc,edgecolor=ec))
    ax.text(x+2.6,5.75,lbl,ha="left",va="center",fontsize=7.6,color="#212121")

import os
HERE=os.path.dirname(os.path.abspath(__file__))
out=os.path.join(HERE,"..","results","figures","Figure_01_methodology_pipeline.png")
plt.savefig(out,dpi=220,bbox_inches="tight",facecolor="white"); plt.close()
print("Saved",out)
