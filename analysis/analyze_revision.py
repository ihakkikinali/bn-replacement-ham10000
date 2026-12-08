"""Analyse the revision-block outputs (rev_out/{results,curves,preds}) and write
LaTeX tables, figures and macros into the paper folder.
usage: python analyze_revision.py <rev_out dir> [<rev_out dir> ...] --paper /home/claude/paper
"""
import sys, json, glob, argparse, os
from pathlib import Path
import numpy as np, pandas as pd
from scipy import stats
from sklearn.metrics import f1_score, confusion_matrix, average_precision_score, precision_recall_fscore_support
import matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt

ap = argparse.ArgumentParser(); ap.add_argument('dirs', nargs='+'); ap.add_argument('--paper', default='/home/claude/paper')
ap.add_argument('--nboot', type=int, default=2000)
A = ap.parse_args()
P = Path(A.paper); (P / 'figures').mkdir(exist_ok=True)
CL = ['akiec', 'bcc', 'bkl', 'df', 'mel', 'nv', 'vasc']; K = 7
BBN = {'resnet50': 'ResNet-50', 'efficientnet_b0': 'EfficientNet-B0'}
plt.rcParams.update({'font.family': 'serif', 'font.size': 8, 'pdf.fonttype': 42})

R, C, PR = {}, {}, {}
for d in A.dirs:
    d = Path(d)
    for f in glob.glob(str(d / 'results' / '*.json')):
        k = Path(f).stem
        if k in R: continue
        R[k] = json.load(open(f))
        cf = d / 'curves' / f'{k}.json'; pf = d / 'preds' / f'{k}.npz'
        if cf.exists(): C[k] = json.load(open(cf))
        if pf.exists():
            z = np.load(pf, allow_pickle=True); PR[k] = (z['probs'], z['labels'].astype(int))
df = pd.DataFrame(R.values())
KEEP = lambda r: not (r['arm'] in ('GN_P1', 'IN_P1') or (r['arm'] == 'LN_P1' and not (r['backbone'] == 'efficientnet_b0' and r['batch_size'] in (4, 16))))
df_all = df.copy()
df = df[[KEEP(r) for _, r in df.iterrows()]].reset_index(drop=True)
df['failed'] = df['test_n_pred_classes'] <= 1
df['slope5'] = [np.polyfit(range(len(C[k][-5:])), [e['train_loss'] for e in C[k][-5:]], 1)[0] if k in C and len(C[k]) > 1 else np.nan for k in df.key]
df.to_csv(P / 'revision_runs.csv', index=False)
print('runs:', len(df)); print(df.groupby(['arm', 'backbone', 'batch_size']).size().to_string())

ARM_LABEL = {'BN': 'BN (train mode)', 'frozenBN': 'Frozen BN', 'BN_resetAffine': r'BN, reset $\gamma,\beta$',
             'BN_resetStats': 'BN, reset run.\\ stats', 'GN_P1': 'GN (P1)', 'IN_P1': 'IN (P1)', 'LN_P1': 'LN (P1)',
             'LN_P1_fp32': 'LN (P1), FP32', 'BN_lrSqrt': r'BN, $\sqrt{\cdot}$-LR', 'GN_P1_lrSqrt': r'GN (P1), $\sqrt{\cdot}$-LR',
             'IN_P1_lrSqrt': r'IN (P1), $\sqrt{\cdot}$-LR', 'BN_cwloss': 'BN, shuffle+CW loss', 'IN_P1_cwloss': 'IN (P1), shuffle+CW loss',
             'IN_P2': 'IN (P2)'}
ORDER = list(ARM_LABEL)

# ---------------- bootstrap helpers ----------------
rng = np.random.default_rng(12345)
def macro_f1(p, y): return f1_score(y, p.argmax(1), average='macro', labels=list(range(K)), zero_division=0)
def boot_idx(n): return rng.integers(0, n, size=(A.nboot, n))

def arm_preds(arm, bb, B):
    ks = sorted(k for k in PR if R[k]['arm'] == arm and R[k]['backbone'] == bb and R[k]['batch_size'] == B)
    return ks, [PR[k] for k in ks]

def boot_mean_f1(preds, idx):
    return np.array([np.mean([macro_f1(p[i], y[i]) for p, y in preds]) for i in idx])

# ---------------- main revision table ----------------
lines = [r"""\begin{table*}[!t]
\centering\small
\caption{Revision experiments (separate block with its own train-mode BN reference; mean$\pm$std over seeds). 95\% CI: percentile bootstrap over test images of the seed-averaged macro-F1. Epochs: completed; Best: epoch of the selected checkpoint; Updates: optimizer steps (mean); Fail: runs predicting a single class.}
\label{tab:new_block}
\begin{tabular}{llcccccccccc}
\hline
\textbf{Backbone} & \textbf{Arm} & \textbf{B} & \textbf{n} & \textbf{Macro-F1} & \textbf{95\% CI} & \textbf{Acc.} & \textbf{AUROC} & \textbf{ECE} & \textbf{Epochs} & \textbf{Best} & \textbf{Updates} \\
\hline"""]
summ = []
for bb in ['resnet50', 'efficientnet_b0']:
    first = True
    for arm in ORDER:
        for B in [4, 8, 16, 32]:
            x = df[(df.arm == arm) & (df.backbone == bb) & (df.batch_size == B)]
            if len(x) == 0: continue
            ks, pr = arm_preds(arm, bb, B)
            ci = ('--', '--')
            if pr:
                n = len(pr[0][1]); bm = boot_mean_f1(pr, boot_idx(n)[:max(200, A.nboot // 4)] if len(pr) > 0 else None)
                ci = (np.percentile(bm, 2.5), np.percentile(bm, 97.5))
            sd = lambda c: x[c].std() if len(x) > 1 else 0.0
            row = dict(backbone=bb, arm=arm, B=B, n=len(x), f1=x.test_macro_f1.mean(), f1sd=sd('test_macro_f1'),
                       acc=x.test_accuracy.mean(), auc=x.test_auroc.mean(), ece=x.test_ece.mean(), ep=x.epochs_run.mean(),
                       best=x.best_epoch.mean(), steps=x.optimizer_steps.mean(), fail=int(x.failed.sum()),
                       nonfin=int(x.total_nonfinite_steps.sum()), ci_lo=ci[0], ci_hi=ci[1])
            summ.append(row)
            cis = '[%.3f, %.3f]' % ci if ci[0] != '--' else '--'
            dag = r"\textsuperscript{\dag}" if row['fail'] else ''
            lines.append(r"%s & %s%s & %d & %d & %.3f$\pm$%.3f & %s & %.3f & %.3f & %.3f & %.1f & %.1f & %d \\" % (
                BBN[bb] if first else '', ARM_LABEL[arm], dag, B, len(x), row['f1'], row['f1sd'], cis, row['acc'], row['auc'], row['ece'],
                row['ep'], row['best'], round(row['steps'])))
            first = False
    lines.append(r'\hline')
lines.append(r"\multicolumn{12}{l}{\footnotesize \dag\ at least one run predicted a single class (failed run); see text.}\\")
lines.append(r"\end{tabular}\end{table*}")
open(P / 'tables_new.tex', 'w').write('\n'.join(lines))
S = pd.DataFrame(summ); S.to_csv(P / 'revision_summary.csv', index=False)
print(S.round(3).to_string())

# ---------------- paired comparisons within the block ----------------
def paired(a1, a2, bb, Bs):
    x = df[(df.backbone == bb) & df.batch_size.isin(Bs)]
    p1 = x[x.arm == a1].set_index(['batch_size', 'seed']).test_macro_f1
    p2 = x[x.arm == a2].set_index(['batch_size', 'seed']).test_macro_f1
    j = p1.to_frame('a').join(p2.to_frame('b'), how='inner')
    if len(j) < 2: return None
    d = j.a - j.b
    try: p = stats.wilcoxon(j.a, j.b, method='exact').pvalue
    except Exception: p = np.nan
    ci = stats.t.interval(0.95, len(d) - 1, loc=d.mean(), scale=d.std(ddof=1) / np.sqrt(len(d))) if d.std() > 0 else (d.mean(), d.mean())
    return dict(cmp=f'{a1} vs {a2}', backbone=bb, Bs=str(Bs), n=len(d), mean=d.mean(), lo=ci[0], hi=ci[1], wins=int((d > 0).sum()), p=p)

def boot_diff(a1, a2, bb, B):
    _, p1 = arm_preds(a1, bb, B); _, p2 = arm_preds(a2, bb, B)
    if not p1 or not p2: return None
    idx = boot_idx(len(p1[0][1]))[:max(200, A.nboot // 4)]
    d = boot_mean_f1(p1, idx) - boot_mean_f1(p2, idx)
    return np.percentile(d, [2.5, 97.5])

PC = []
for bb in BBN:
    for a1, a2, Bs in [('frozenBN', 'BN', [4, 32]), ('BN', 'GN_P1', [4]), ('BN', 'IN_P1', [4]), ('BN', 'LN_P1', [4]),
                       ('frozenBN', 'IN_P1', [4]), ('BN', 'BN_resetAffine', [4, 32]), ('BN', 'BN_resetStats', [4]),
                       ('BN_lrSqrt', 'BN', [4]), ('GN_P1_lrSqrt', 'GN_P1', [4]), ('IN_P1_lrSqrt', 'IN_P1', [4]),
                       ('BN_lrSqrt', 'IN_P1_lrSqrt', [4]), ('BN_lrSqrt', 'GN_P1_lrSqrt', [4]),
                       ('BN_cwloss', 'BN', [4]), ('IN_P1_cwloss', 'IN_P1', [4]), ('BN_cwloss', 'IN_P1_cwloss', [4]),
                       ('LN_P1_fp32', 'LN_P1', [4, 16])]:
        r = paired(a1, a2, bb, Bs)
        if r:
            if len(Bs) == 1:
                bd = boot_diff(a1, a2, bb, Bs[0]); r['boot_lo'], r['boot_hi'] = (bd if bd is not None else (np.nan, np.nan))
            PC.append(r)
PC = pd.DataFrame(PC); PC.to_csv(P / 'revision_paired.csv', index=False); print(PC.round(4).to_string())

# frozen BN vs train-mode BN across all B (main-grid BN for B=8,16 is a different block -> only B in block)
# ---------------- class-wise table at B=4 ----------------
cw_rows = []
for bb in BBN:
    for arm in ['BN', 'frozenBN', 'IN_P1', 'GN_P1', 'LN_P1']:
        ks, pr = arm_preds(arm, bb, 4)
        if not pr: continue
        per = []
        for p, y in pr:
            pred = p.argmax(1)
            prec, rec, f1, _ = precision_recall_fscore_support(y, pred, labels=list(range(K)), zero_division=0)
            cm = confusion_matrix(y, pred, labels=list(range(K)))
            spec = [(cm.sum() - cm[c].sum() - cm[:, c].sum() + cm[c, c]) / (cm.sum() - cm[c].sum()) for c in range(K)]
            apc = [average_precision_score((y == c).astype(int), p[:, c]) for c in range(K)]
            per.append(np.array([rec, spec, prec, f1, apc]))
        m = np.mean(per, 0)
        for c in range(K):
            cw_rows.append(dict(backbone=bb, arm=arm, cls=CL[c], sens=m[0, c], spec=m[1, c], prec=m[2, c], f1=m[3, c], ap=m[4, c]))
CW = pd.DataFrame(cw_rows); CW.to_csv(P / 'revision_classwise.csv', index=False)
if len(CW):
    L = [r"""\begin{table*}[!t]
\centering\footnotesize
\caption{Class-wise test performance at batch size 4 (mean over three seeds; P1 for the replacements). Sens: sensitivity (recall); Spec: specificity; Prec: precision; AP: one-vs-rest average precision (PR-AUC). Test counts: akiec 46, bcc 71, bkl 168, df 20, mel 165, nv 992, vasc 19.}
\label{tab:classwise}
\begin{tabular}{ll""" + 'c' * 7 + r"""}
\hline
 & & """ + ' & '.join(r'\textbf{%s}' % c for c in CL) + r""" \\
\hline"""]
    for bb in BBN:
        L.append(r"\multicolumn{9}{l}{\textit{%s}} \\" % BBN[bb])
        for arm in ['BN', 'frozenBN', 'IN_P1', 'GN_P1', 'LN_P1']:
            x = CW[(CW.backbone == bb) & (CW.arm == arm)].set_index('cls')
            if not len(x): continue
            for met, nm in [('sens', 'Sens'), ('spec', 'Spec'), ('prec', 'Prec'), ('f1', 'F1'), ('ap', 'AP')]:
                L.append((ARM_LABEL[arm] if met == 'sens' else '') + ' & ' + nm + ' & ' + ' & '.join('%.2f' % x.loc[c, met] for c in CL) + r' \\')
            L.append(r'\hline')
    L.append(r"\end{tabular}\end{table*}")
    open(P / 'tables_classwise.tex', 'w').write('\n'.join(L))

# ---------------- confusion matrices (B=4, summed over seeds, row-normalised) ----------------
arms_cm = ['BN', 'frozenBN', 'IN_P1', 'GN_P1', 'LN_P1']
fig, axes = plt.subplots(2, 5, figsize=(10.5, 4.4))
for i, bb in enumerate(BBN):
    for j, arm in enumerate(arms_cm):
        ax = axes[i, j]; ks, pr = arm_preds(arm, bb, 4)
        if not pr: ax.axis('off'); continue
        cm = sum(confusion_matrix(y, p.argmax(1), labels=list(range(K))) for p, y in pr).astype(float)
        cmn = cm / cm.sum(1, keepdims=True)
        ax.imshow(cmn, vmin=0, vmax=1, cmap='Blues')
        for a in range(K):
            for b in range(K):
                ax.text(b, a, '%.2f' % cmn[a, b], ha='center', va='center', fontsize=4.5, color='white' if cmn[a, b] > 0.5 else 'black')
        ax.set_xticks(range(K)); ax.set_yticks(range(K)); ax.set_xticklabels(CL, rotation=90, fontsize=5.5); ax.set_yticklabels(CL, fontsize=5.5)
        ax.set_title(f'{BBN[bb]}\n{ARM_LABEL[arm]}'.replace('$', '').replace('\\', ''), fontsize=6.5)
        if j == 0: ax.set_ylabel('true')
fig.tight_layout(); fig.savefig(P / 'figures' / 'confusion_b4.pdf'); plt.close(fig)

# ---------------- reliability diagrams (B=4, pooled over seeds) ----------------
fig, axes = plt.subplots(1, 2, figsize=(7, 2.8), sharey=True)
for ax, bb in zip(axes, BBN):
    for arm, col in [('BN', '#1f4e8c'), ('frozenBN', '#2a9df4'), ('IN_P1', '#b84a1a'), ('GN_P1', '#1a7a52')]:
        ks, pr = arm_preds(arm, bb, 4)
        if not pr: continue
        conf = np.concatenate([p.max(1) for p, y in pr]); cor = np.concatenate([(p.argmax(1) == y) for p, y in pr]).astype(float)
        o = np.argsort(conf); conf, cor = conf[o], cor[o]; bins = np.array_split(np.arange(len(conf)), 15)
        ax.plot([conf[b].mean() for b in bins], [cor[b].mean() for b in bins], marker='o', ms=3, color=col, label=ARM_LABEL[arm].replace('$', '').replace('\\', ''))
    ax.plot([0, 1], [0, 1], 'k--', lw=0.7); ax.set_title(BBN[bb]); ax.set_xlabel('confidence (equal-mass bins)')
axes[0].set_ylabel('accuracy'); axes[0].legend(fontsize=6, frameon=False)
fig.tight_layout(); fig.savefig(P / 'figures' / 'reliability_b4.pdf'); plt.close(fig)

# ---------------- LN collapse traces ----------------
fig, axes = plt.subplots(1, 3, figsize=(8, 2.5))
for k in sorted(C):
    if not (R[k]['arm'] in ('LN_P1', 'LN_P1_fp32') and R[k]['backbone'] == 'efficientnet_b0'): continue
    h = C[k]; ep = [e['epoch'] for e in h]; ls = '-' if R[k]['arm'] == 'LN_P1' else '--'
    col = '#c0392b' if R[k]['test_n_pred_classes'] <= 1 else '#555555'
    lab = f"B{R[k]['batch_size']} s{R[k]['seed']} {'FP32' if 'fp32' in k else 'fp16'}"
    axes[0].plot(ep, [e['train_loss'] for e in h], ls=ls, color=col, lw=0.8, label=lab)
    axes[1].plot(ep, [e['val_f1'] for e in h], ls=ls, color=col, lw=0.8)
    axes[2].plot(ep, [e['grad_norm_mean'] for e in h], ls=ls, color=col, lw=0.8)
for ax, t in zip(axes, ['training loss', 'validation macro-F1', 'mean gradient norm']): ax.set_title(t); ax.set_xlabel('epoch')
axes[2].set_yscale('log'); axes[0].legend(fontsize=4.5, frameon=False, ncol=2)
fig.tight_layout(); fig.savefig(P / 'figures' / 'ln_collapse_traces.pdf'); plt.close(fig)

# ---------------- BN statistic divergence ----------------
dv = []
for k, r in R.items():
    if r.get('bn_stat_divergence'):
        dv.append(dict(arm=r['arm'], backbone=r['backbone'], B=r['batch_size'], seed=r['seed'],
                       mean_dev=r['bn_stat_divergence']['mean_dev'], logvar_dev=r['bn_stat_divergence']['logvar_dev']))
DV = pd.DataFrame(dv)
if len(DV):
    DV.to_csv(P / 'revision_bn_divergence.csv', index=False)
    print(DV.groupby(['arm', 'backbone', 'B'])[['mean_dev', 'logvar_dev']].mean().round(3).to_string())

# ---------------- collapse summary ----------------
col = df[df.arm.str.startswith('LN_P1') & (df.backbone == 'efficientnet_b0')]
print(col[['key', 'test_macro_f1', 'test_accuracy', 'test_n_pred_classes', 'best_epoch', 'epochs_run', 'total_nonfinite_steps']].to_string())
print('done')
