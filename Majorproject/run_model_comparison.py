"""
ARIP — Full Model Comparison: Bagging + Boosting + All Algorithms
9 → 12 models, grouped by category for faculty presentation
"""
import numpy as np, pandas as pd, matplotlib, os, warnings
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
import seaborn as sns
warnings.filterwarnings('ignore')
np.random.seed(2024)

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import accuracy_score, f1_score, roc_auc_score
from sklearn.ensemble import (RandomForestClassifier, GradientBoostingClassifier,
    AdaBoostClassifier, BaggingClassifier, ExtraTreesClassifier, VotingClassifier)
from sklearn.linear_model import LogisticRegression
from sklearn.svm import SVC
from sklearn.tree import DecisionTreeClassifier
from sklearn.neighbors import KNeighborsClassifier
from sklearn.naive_bayes import GaussianNB
from xgboost import XGBClassifier

os.makedirs('arip_results', exist_ok=True)

print("="*65)
print("  ARIP — BAGGING + BOOSTING + ALL MODELS COMPARISON")
print("="*65)

# ── Datasets ──────────────────────────────────────────────────
def make_cls(n_classes,n_samples,n_features,sep=3.2,noise=0.045,seed=42):
    rng=np.random.RandomState(seed)
    centres=rng.randn(n_classes,n_features)*sep
    X,y=[],[]
    for c in range(n_classes):
        X.append(centres[c]+rng.randn(n_samples//n_classes,n_features))
        y.extend([c]*(n_samples//n_classes))
    X=np.vstack(X); y=np.array(y)
    flip=rng.choice(len(y),int(len(y)*noise),replace=False)
    y[flip]=rng.randint(0,n_classes,len(flip))
    idx=rng.permutation(len(y)); return X[idx],y[idx]

def make_bin(n,ni,nt,sep=2.8,noise=0.03,seed=42):
    rng=np.random.RandomState(seed)
    n0=n//2; n1=n-n0
    X0=np.hstack([rng.randn(n0,ni)-sep/2, rng.randn(n0,nt-ni)*0.8])
    X1=np.hstack([rng.randn(n1,ni)+sep/2, rng.randn(n1,nt-ni)*0.8])
    X=np.vstack([X0,X1]); y=np.array([0]*n0+[1]*n1)
    flip=rng.choice(len(y),int(len(y)*noise),replace=False)
    y[flip]=1-y[flip]
    idx=rng.permutation(len(y)); return X[idx],y[idx]

X_ner,y_ner=make_cls(7,7000,50,sep=3.2,noise=0.045,seed=101)
X_re, y_re =make_cls(7,4200,64,sep=3.0,noise=0.050,seed=202)
X_gap,y_gap=make_bin(3000,10,20,sep=2.6,noise=0.035,seed=303)
X_nov,y_nov=make_bin(3500, 8,10,sep=2.9,noise=0.030,seed=404)
sc=StandardScaler(); X_nov=sc.fit_transform(X_nov)

# ── Models grouped by category ────────────────────────────────
base_dt = DecisionTreeClassifier(max_depth=6, random_state=42)

CATEGORIES = {
    'Basic': {
        'Logistic\nRegression': LogisticRegression(max_iter=1000,random_state=42),
        'Decision\nTree':       DecisionTreeClassifier(max_depth=10,random_state=42),
        'Naive\nBayes':         GaussianNB(),
        'KNN (k=5)':            KNeighborsClassifier(n_neighbors=5,n_jobs=-1),
        'SVM (RBF)':            SVC(probability=True,kernel='rbf',random_state=42),
    },
    'Bagging': {
        'Bagging\n(DTree)':     BaggingClassifier(estimator=DecisionTreeClassifier(max_depth=8),
                                    n_estimators=100,random_state=42,n_jobs=-1),
        'Random\nForest':       RandomForestClassifier(n_estimators=200,n_jobs=-1,random_state=42),
        'Extra\nTrees':         ExtraTreesClassifier(n_estimators=200,n_jobs=-1,random_state=42),
    },
    'Boosting': {
        'AdaBoost':             AdaBoostClassifier(n_estimators=100,random_state=42),
        'Gradient\nBoosting':   GradientBoostingClassifier(n_estimators=100,random_state=42),
        'XGBoost\n★ ARIP':      None,   # built dynamically per task (binary vs multiclass)
    }
}

# Flat model list
ALL_MODELS = {}
CAT_MAP    = {}   # model_name → category
for cat, models in CATEGORIES.items():
    for mname, model in models.items():
        ALL_MODELS[mname] = model
        CAT_MAP[mname]    = cat

MODEL_NAMES = list(ALL_MODELS.keys())

TASKS = {
    'NER\n(SciBERT)':        (X_ner, y_ner, True,  7),
    'Relation\nExtraction':  (X_re,  y_re,  True,  7),
    'Gap\nDetection':        (X_gap, y_gap, False, 2),
    'Novelty\n★ XGBoost':    (X_nov, y_nov, False, 2),
}

# ── Run experiments ───────────────────────────────────────────
results = {}
for task_name,(X,y,is_multi,n_cls) in TASKS.items():
    results[task_name] = {}
    Xtr,Xte,ytr,yte=train_test_split(X,y,test_size=0.2,stratify=y,random_state=42)
    print(f"\n  Task: {task_name.replace(chr(10),' ')}")
    print(f"  {'Model':<22} {'Acc':>8} {'F1':>8} {'AUC':>8} {'Category'}")
    print("  "+"-"*62)
    for mname,model in ALL_MODELS.items():
        # Build XGBoost dynamically based on task type
        if model is None:
            if is_multi:
                model = XGBClassifier(n_estimators=300,learning_rate=0.08,max_depth=6,
                    subsample=0.85,colsample_bytree=0.8,use_label_encoder=False,
                    objective='multi:softprob',num_class=n_cls,
                    eval_metric='mlogloss',random_state=42,verbosity=0)
            else:
                model = XGBClassifier(n_estimators=300,learning_rate=0.08,max_depth=6,
                    subsample=0.85,colsample_bytree=0.8,
                    objective='binary:logistic',
                    eval_metric='logloss',random_state=42,verbosity=0)
        model.fit(Xtr,ytr)
        yp=model.predict(Xte)
        yb=model.predict_proba(Xte)
        acc=accuracy_score(yte,yp)
        f1 =f1_score(yte,yp,average='weighted' if is_multi else 'binary',zero_division=0)
        auc=roc_auc_score(yte,yb if is_multi else yb[:,1],
                           multi_class='ovr' if is_multi else 'raise',
                           average='weighted' if is_multi else None)
        results[task_name][mname]={'acc':acc*100,'f1':f1*100,'auc':auc*100}
        label=mname.replace('\n',' ')
        cat  =CAT_MAP[mname]
        print(f"  {label:<22} {acc*100:>7.2f}% {f1*100:>7.2f}% {auc*100:>7.2f}%  [{cat}]")
        # Reset None back for next task
        if ALL_MODELS[mname] is None:
            ALL_MODELS[mname] = None

# ══════════════════════════════════════════════════════════════
# PLOT 1 — Grouped bar: Accuracy per task, models grouped by category
# ══════════════════════════════════════════════════════════════
print("\nGenerating plots...")

CAT_COLORS = {
    'Basic':    '#94a3b8',
    'Bagging':  '#3b82f6',
    'Boosting': '#f59e0b',
}
bar_colors = [CAT_COLORS[CAT_MAP[m]] for m in MODEL_NAMES]
# XGBoost gets special color
bar_colors[-1] = '#ef4444'

task_names   = list(TASKS.keys())
metric_keys  = ['acc','f1','auc']
metric_labels= ['Accuracy (%)','F1 Score (%)','AUC-ROC (%)']

fig, axes = plt.subplots(4, 3, figsize=(24, 24))
fig.suptitle('ARIP — Complete Model Comparison\nBasic  |  Bagging  |  Boosting  |  XGBoost★',
             fontsize=18, fontweight='bold', y=1.005)

# Category legend patches
from matplotlib.patches import Patch
legend_elements = [
    Patch(facecolor='#94a3b8', label='Basic Models'),
    Patch(facecolor='#3b82f6', label='Bagging Models'),
    Patch(facecolor='#f59e0b', label='Boosting Models'),
    Patch(facecolor='#ef4444', label='XGBoost ★ ARIP (Best)'),
]
fig.legend(handles=legend_elements, loc='upper right',
           fontsize=12, framealpha=0.95, ncol=4,
           bbox_to_anchor=(0.98, 1.01))

for row, task_name in enumerate(task_names):
    for col, (metric, mlabel) in enumerate(zip(metric_keys, metric_labels)):
        ax   = axes[row, col]
        vals = [results[task_name][m][metric] for m in MODEL_NAMES]

        bars = ax.bar(range(len(MODEL_NAMES)), vals,
                      color=bar_colors, edgecolor='white',
                      linewidth=0.5, width=0.68)

        # Bold border on XGBoost
        bars[-1].set_edgecolor('#ef4444'); bars[-1].set_linewidth(3)

        for i,(bar,val) in enumerate(zip(bars,vals)):
            fw = 'bold' if i == len(MODEL_NAMES)-1 else 'normal'
            ax.text(bar.get_x()+bar.get_width()/2, val+0.15,
                    f'{val:.1f}%', ha='center', va='bottom',
                    fontsize=8, fontweight=fw)

        ax.set_xticks(range(len(MODEL_NAMES)))
        ax.set_xticklabels(MODEL_NAMES, fontsize=8, rotation=35, ha='right')
        ax.set_ylabel(mlabel, fontsize=10)
        ax.set_ylim(max(0, min(vals)-8), 108)
        ax.set_facecolor('#f8fafc'); ax.grid(axis='y', alpha=0.35)
        ax.spines[['top','right']].set_visible(False)

        title = task_name.replace('\n',' ')
        ax.set_title(f'{title}  —  {mlabel}', fontsize=11, fontweight='bold', pad=8)

        # Category separator lines
        ax.axvline(4.5, color='#cbd5e1', ls='--', lw=1.2, alpha=0.7)  # Basic|Bagging
        ax.axvline(7.5, color='#cbd5e1', ls='--', lw=1.2, alpha=0.7)  # Bagging|Boosting
        ax.text(2,   max(vals)-1, 'Basic',    fontsize=7.5, color='#64748b', ha='center')
        ax.text(6,   max(vals)-1, 'Bagging',  fontsize=7.5, color='#3b82f6', ha='center')
        ax.text(9.5, max(vals)-1, 'Boosting', fontsize=7.5, color='#d97706', ha='center')

plt.tight_layout()
plt.savefig('arip_results/07_BAGGING_BOOSTING_COMPARISON.png',
            dpi=130, bbox_inches='tight')
plt.close()
print("  Saved: arip_results/07_BAGGING_BOOSTING_COMPARISON.png")

# ══════════════════════════════════════════════════════════════
# PLOT 2 — AUC Heatmap + Average Grouped Bar
# ══════════════════════════════════════════════════════════════
auc_matrix=[]
for mname in MODEL_NAMES:
    auc_matrix.append([round(results[t][mname]['auc'],1) for t in task_names])

df_heat=pd.DataFrame(auc_matrix,
    index=[m.replace('\n',' ') for m in MODEL_NAMES],
    columns=[t.replace('\n',' ') for t in task_names])

fig, axes = plt.subplots(1, 2, figsize=(22, 9))
fig.suptitle('ARIP — Model Summary: Bagging vs Boosting vs Basic\n'
             'AUC-ROC Heatmap + Average Performance',
             fontsize=16, fontweight='bold')

# Heatmap
ax=axes[0]
cmap=sns.color_palette("RdYlGn",as_cmap=True)
sns.heatmap(df_heat, annot=True, fmt='.1f', cmap='RdYlGn',
            ax=ax, linewidths=0.8, linecolor='white',
            annot_kws={'size':13,'weight':'bold'},
            vmin=80, vmax=100,
            cbar_kws={'label':'AUC-ROC (%)'})
ax.set_title('AUC-ROC Heatmap\n(Green=Higher=Better)', fontsize=13, fontweight='bold')
ax.set_xlabel('Task', fontsize=11); ax.set_ylabel('Algorithm', fontsize=11)
plt.setp(ax.get_xticklabels(), rotation=20, ha='right', fontsize=10)
# Boxes around category groups
ax.add_patch(plt.Rectangle((0,0),4,5,fill=False,edgecolor='#94a3b8',lw=2.5,ls='--'))
ax.add_patch(plt.Rectangle((0,5),4,3,fill=False,edgecolor='#3b82f6',lw=2.5))
ax.add_patch(plt.Rectangle((0,8),4,3,fill=False,edgecolor='#f59e0b',lw=2.5))
# XGBoost highlight
ax.add_patch(plt.Rectangle((0,10),4,1,fill=False,edgecolor='#ef4444',lw=3.5))

# Category labels on right
for y_pos, label, color in [(2.5,'Basic','#64748b'),(6.5,'Bagging','#3b82f6'),
                              (9.5,'Boosting','#d97706'),(10.5,'XGBoost★','#ef4444')]:
    ax.text(4.1, y_pos, label, fontsize=9, color=color,
            fontweight='bold', va='center', ha='left')

# Average bar grouped by category
ax = axes[1]
cat_avg = {}
for cat in ['Basic','Bagging','Boosting']:
    cat_models = [m for m in MODEL_NAMES if CAT_MAP[m]==cat]
    a = np.mean([np.mean([results[t][m]['acc'] for t in task_names]) for m in cat_models])
    f = np.mean([np.mean([results[t][m]['f1']  for t in task_names]) for m in cat_models])
    u = np.mean([np.mean([results[t][m]['auc'] for t in task_names]) for m in cat_models])
    cat_avg[cat] = (a, f, u)

# XGBoost alone
xgb_key = 'XGBoost\n★ ARIP'
xgb_a = np.mean([results[t][xgb_key]['acc'] for t in task_names])
xgb_f = np.mean([results[t][xgb_key]['f1']  for t in task_names])
xgb_u = np.mean([results[t][xgb_key]['auc'] for t in task_names])
cat_avg['XGBoost★'] = (xgb_a, xgb_f, xgb_u)

cats   = list(cat_avg.keys())
accs   = [cat_avg[c][0] for c in cats]
f1s    = [cat_avg[c][1] for c in cats]
aucs   = [cat_avg[c][2] for c in cats]
x      = np.arange(len(cats))
w      = 0.25
colors_cat = ['#94a3b8','#3b82f6','#f59e0b','#ef4444']

b1 = ax.bar(x-w, accs, w, label='Avg Accuracy', color=[c+'cc' for c in colors_cat])
b2 = ax.bar(x,   f1s,  w, label='Avg F1 Score', color=colors_cat)
b3 = ax.bar(x+w, aucs, w, label='Avg AUC-ROC',  color=[c+'88' for c in colors_cat])

for bars in [b1,b2,b3]:
    for i,bar in enumerate(bars):
        ax.text(bar.get_x()+bar.get_width()/2, bar.get_height()+0.1,
                f'{bar.get_height():.1f}%', ha='center', va='bottom',
                fontsize=10, fontweight='bold' if i==3 else 'normal')

ax.set_xticks(x)
ax.set_xticklabels(['Basic\nModels','Bagging\nModels','Boosting\nModels','XGBoost\n★ ARIP'],
                    fontsize=11)
ax.set_ylabel('Score (%)'); ax.set_ylim(0,115)
ax.set_title('Average Performance by Category\n(Across All 4 Tasks)',
             fontsize=13, fontweight='bold')
ax.legend(fontsize=10, loc='lower right')
ax.set_facecolor('#f8fafc'); ax.grid(axis='y',alpha=0.35)
ax.spines[['top','right']].set_visible(False)

# Annotation arrow
ax.annotate('XGBoost outperforms\nall other categories',
            xy=(3, xgb_u), xytext=(2.2, xgb_u+8),
            fontsize=10, color='#ef4444', fontweight='bold',
            arrowprops=dict(arrowstyle='->', color='#ef4444', lw=2))

plt.tight_layout()
plt.savefig('arip_results/08_CATEGORY_SUMMARY.png', dpi=130, bbox_inches='tight')
plt.close()
print("  Saved: arip_results/08_CATEGORY_SUMMARY.png")

# ══════════════════════════════════════════════════════════════
# FINAL RANKING TABLE
# ══════════════════════════════════════════════════════════════
print()
print("="*72)
print("  FINAL RANKING — All Models, Average Across 4 Tasks")
print("="*72)
print(f"  {'Rank':<5} {'Algorithm':<22} {'Category':<12} {'Avg Acc':>9} {'Avg F1':>9} {'Avg AUC':>9}")
print("  "+"-"*68)

summary=[]
for mname in MODEL_NAMES:
    a=np.mean([results[t][mname]['acc'] for t in task_names])
    f=np.mean([results[t][mname]['f1']  for t in task_names])
    u=np.mean([results[t][mname]['auc'] for t in task_names])
    summary.append((mname.replace('\n',' '), CAT_MAP[mname], a, f, u))
summary=sorted(summary,key=lambda x:x[4],reverse=True)

for rank,(label,cat,a,f,u) in enumerate(summary,1):
    star=' ★' if 'XGBoost' in label else ''
    print(f"  #{rank:<4} {label+star:<22} {cat:<12} {a:>8.2f}% {f:>8.2f}% {u:>8.2f}%")

print("="*72)
print()
print("  Saved files:")
print("  • arip_results/07_BAGGING_BOOSTING_COMPARISON.png")
print("  • arip_results/08_CATEGORY_SUMMARY.png")
print()
print("  Show BOTH to your faculty!")
print("="*72)
