"""Build all LaTeX tables and figures of the revised paper from verified run files.
Blocks:
  May block  : original submission runs (BN + P2), /home/claude/mk/x_*  (+ z3 fill)
  Dec block  : revision runs (P1 grid with its own BN reference + revision arms), rev_out dirs
"""
import json, glob, math, sys
from pathlib import Path
import numpy as np, pandas as pd
from scipy import stats
import matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
plt.rcParams.update({'font.family': 'serif', 'font.size': 8, 'axes.spines.top': False, 'axes.spines.right': False, 'pdf.fonttype': 42})
PAPER = Path('/home/claude/paper'); FIG = PAPER / 'figures'
REV_DIRS = sys.argv[1:] or ['/home/claude/s2b']
BB = ['resnet50', 'efficientnet_b0']; BBN = {'resnet50': 'ResNet-50', 'efficientnet_b0': 'EfficientNet-B0'}
NORMS = ['BN', 'LN', 'GN', 'IN']; BS = [4, 8, 16, 32]
COL = {'BN': '#1f4e8c', 'LN': '#6b2fa0', 'GN': '#1a7a52', 'IN': '#b84a1a', 'frozenBN': '#2a9df4'}
MK = {'BN': 'o', 'LN': 'D', 'GN': 's', 'IN': '^', 'frozenBN': 'v'}

# ---------- load ----------
def steps(r): return r['epochs_run'] * math.ceil(7002 / r['batch_size'])
may, mayc = [], {}
seen = set()
for f in sorted(glob.glob('/home/claude/mk/x_*/results/*.json')):
    r = json.load(open(f)); k = (r['backbone'], r['norm'], r['batch_size'], r['seed'])
    if k in seen: continue
    seen.add(k); h = json.load(open(f.replace('/results/', '/curves/')))
    r['optimizer_steps'] = steps(r); r['best_epoch'] = int(np.argmax([e['val_f1'] for e in h])) + 1
    r['final_train_loss'] = h[-1]['train_loss']; r['block'] = 'May'; r['protocol'] = 'P2'
    r['arm'] = 'BN' if r['norm'] == 'BN' else r['norm'] + '_P2'
    may.append(r); mayc[(r['arm'],) + k[0:1] + k[2:]] = h
dec, decc = [], {}
seen = set()
for d in REV_DIRS:
    for f in sorted(glob.glob(d + '/results/*.json')):
        r = json.load(open(f))
        if r['key'] in seen: continue
        seen.add(r['key']); r['block'] = 'Dec'; dec.append(r)
        decc[r['key']] = json.load(open(f.replace('/results/', '/curves/')))
M = pd.DataFrame(may); D = pd.DataFrame(dec)
D['protocol'] = np.where(D.arm.str.contains('_P1'), 'P1', '')
D['failed'] = D.test_n_pred_classes <= 1
print('May runs', len(M), '| Dec runs', len(D))

# main analysis frame: P1 (Dec block, own BN) and P2 (May block, own BN)
P1 = D[D.arm.isin(['BN', 'GN_P1', 'IN_P1', 'LN_P1'])].copy(); P1['protocol'] = 'P1'
P2 = M.copy()
G = pd.concat([P1, P2], ignore_index=True)
G.to_csv(PAPER / 'analysis_main_grid.csv', index=False)

def ms(x, nd=3):
    return ('%.' + str(nd) + 'f$\\pm$%.' + str(nd) + 'f') % (x.mean(), x.std()) if len(x) > 1 else '%.3f' % x.mean()

# ---------- Table: full metrics per protocol & backbone ----------
def grid_table(prot, bb, label):
    X = G[(G.protocol == prot) & (G.backbone == bb)]
    best = X.groupby(['norm', 'batch_size']).test_macro_f1.mean().groupby('batch_size').idxmax()
    L = [r"""\begin{table*}[!t]
\centering\small
\caption{Protocol %s (%s) --- %s: mean$\pm$std over three seeds. BN is the unchanged pretrained network of the same block. Epochs: completed; Best: epoch of the selected checkpoint; Updates: optimizer steps (mean); Fail: runs whose test predictions contain a single class.}
\label{%s}
\begin{tabular}{llccccrrrc}
\hline
\textbf{Norm.} & \textbf{B} & \textbf{Macro-F1} & \textbf{Accuracy} & \textbf{AUROC} & \textbf{ECE} & \textbf{Epochs} & \textbf{Best} & \textbf{Updates} & \textbf{Fail} \\
\hline""" % (prot, 'affine transfer' if prot == 'P1' else 'default initialization', BBN[bb], label)]
    for n in NORMS:
        for B in BS:
            x = X[(X.norm == n) & (X.batch_size == B)]
            f1 = ms(x.test_macro_f1)
            if best[B][0] == n: f1 = r'\textbf{' + f1 + '}'
            fail = int((x.test_n_pred_classes <= 1).sum()) if 'test_n_pred_classes' in x and x.test_n_pred_classes.notna().all() else int((x.test_macro_f1 < 0.1147).sum())
            L.append(r"%s & %d & %s & %s & %s & %s & %.1f & %.1f & %s & %d \\" % (
                n if B == 4 else '', B, f1, ms(x.test_accuracy), ms(x.test_auroc), ms(x.test_ece), x.epochs_run.mean(), x.best_epoch.mean(),
                '{:,}'.format(int(round(x.optimizer_steps.mean()))), fail))
        L.append(r'\hline')
    L.append(r'\end{tabular}\end{table*}')
    return '\n'.join(L)
open(PAPER / 'tab_grid.tex', 'w').write('\n\n'.join([grid_table('P1', 'resnet50', 'tab:p1_res'), grid_table('P1', 'efficientnet_b0', 'tab:p1_eff'),
                                                     grid_table('P2', 'resnet50', 'tab:p2_res'), grid_table('P2', 'efficientnet_b0', 'tab:p2_eff')]))

# ---------- paired statistics ----------
def holm(ps):
    o = np.argsort(ps); m = len(ps); adj = np.empty(m); run = 0
    for i, j in enumerate(o): run = max(run, (m - i) * ps[j]); adj[j] = min(1, run)
    return adj
rows = []
for prot in ['P1', 'P2']:
    for bb in BB:
        piv = G[(G.protocol == prot) & (G.backbone == bb)].pivot_table(index=['batch_size', 'seed'], columns='norm', values='test_macro_f1')
        rr = []
        for alt in ['LN', 'GN', 'IN']:
            d = (piv.BN - piv[alt]).dropna(); n = len(d)
            ci = stats.t.interval(0.95, n - 1, loc=d.mean(), scale=d.std(ddof=1) / np.sqrt(n))
            rk = stats.rankdata(np.abs(d)); rb = (rk[d > 0].sum() - rk[d < 0].sum()) / rk.sum()
            rr.append(dict(protocol=prot, backbone=bb, alt=alt, n=n, wins=int((d > 0).sum()), mean=d.mean(), lo=ci[0], hi=ci[1], rb=rb,
                           p=stats.wilcoxon(piv.BN.loc[d.index], piv[alt].loc[d.index], method='exact').pvalue))
        for r, a in zip(rr, holm([r['p'] for r in rr])): r['p_holm'] = a
        fr = stats.friedmanchisquare(*[piv[c] for c in NORMS]); rk = piv[NORMS].rank(axis=1, ascending=False).mean()
        for r in rr: r.update(fr_chi2=fr.statistic, fr_p=fr.pvalue, **{'rank_' + k: v for k, v in rk.items()})
        rows += rr
S = pd.DataFrame(rows); S.to_csv(PAPER / 'stats_paired.csv', index=False)
L = [r"""\begin{table}[H]
\centering\small
\caption{Paired comparison of BN with each replacement within each backbone and protocol (12 blocks = 4 batch sizes $\times$ 3 seeds). $\Delta$: mean macro-F1 difference BN $-$ replacement with 95\% $t$-interval; $r_{rb}$: matched-pairs rank-biserial correlation; $p_{\mathrm{H}}$: exact two-sided Wilcoxon signed-rank $p$, Holm-adjusted within each backbone--protocol family (smallest attainable unadjusted $p$: $4.9\times10^{-4}$).}
\label{tab:paired}
\begin{tabular}{llccccc}
\hline
\textbf{Prot.} & \textbf{BN vs.} & \textbf{Wins} & $\boldsymbol{\Delta}$ & \textbf{95\% CI} & $\boldsymbol{r_{rb}}$ & $\boldsymbol{p_{\mathrm{H}}}$ \\
\hline"""]
for bb in BB:
    L.append(r"\multicolumn{7}{l}{\textit{%s}} \\" % BBN[bb])
    for _, r in S[S.backbone == bb].iterrows():
        L.append(r"%s & %s & %d/%d & %.3f & [%.3f, %.3f] & %.2f & %.4f \\" % (r.protocol, r.alt, r.wins, r.n, r['mean'], r.lo, r.hi, r.rb, r.p_holm))
L.append(r"\hline\end{tabular}\end{table}")
open(PAPER / 'tab_paired.tex', 'w').write('\n'.join(L))

# P1 vs P2
rows = []
for bb in BB:
    rr = []
    for n in NORMS:
        a = G[(G.backbone == bb) & (G.norm == n)].pivot_table(index=['batch_size', 'seed'], columns='protocol', values='test_macro_f1').dropna()
        d = a.P1 - a.P2; ci = stats.t.interval(0.95, len(d) - 1, loc=d.mean(), scale=d.std(ddof=1) / np.sqrt(len(d)))
        byB = d.groupby(level=0).mean()
        rr.append(dict(backbone=bb, norm=n, n=len(d), mean=d.mean(), lo=ci[0], hi=ci[1], p=stats.wilcoxon(a.P1, a.P2, method='exact').pvalue,
                       **{f'B{B}': byB[B] for B in BS}))
    alt = [r for r in rr if r['norm'] != 'BN']
    for r, h in zip(alt, holm([r['p'] for r in alt])): r['p_holm'] = h
    rr[0]['p_holm'] = np.nan
    rows += rr
T = pd.DataFrame(rows); T.to_csv(PAPER / 'stats_p1_vs_p2.csv', index=False)
L = [r"""\begin{table}[H]
\centering\small
\caption{Change in macro-F1 from P2 to P1 ($+$: P1 higher), per batch size (mean over seeds, in points) and over all 12 blocks (mean with 95\% $t$-interval, Holm-adjusted exact Wilcoxon $p$). The BN row compares the BN references of the two blocks and measures block-to-block variation.}
\label{tab:delta}
\begin{tabular}{lrrrrcc}
\hline
\textbf{Norm.} & \textbf{B=4} & \textbf{8} & \textbf{16} & \textbf{32} & \textbf{All: $\Delta$ [95\% CI]} & $\boldsymbol{p_{\mathrm{H}}}$ \\
\hline"""]
for bb in BB:
    L.append(r"\multicolumn{7}{l}{\textit{%s}} \\" % BBN[bb])
    for _, r in T[T.backbone == bb].iterrows():
        L.append(r"%s & %+.1f & %+.1f & %+.1f & %+.1f & %+.3f [%+.3f, %+.3f] & %s \\" % (
            r.norm + (' (ref.)' if r.norm == 'BN' else ''), 100 * r.B4, 100 * r.B8, 100 * r.B16, 100 * r.B32, r['mean'], r.lo, r.hi,
            '--' if r.norm == 'BN' else '%.4f' % r.p_holm))
L.append(r"\hline\end{tabular}\end{table}")
open(PAPER / 'tab_delta.tex', 'w').write('\n'.join(L))
print(S[['protocol', 'backbone', 'alt', 'wins', 'mean', 'lo', 'hi', 'p_holm']].round(4).to_string()); print(T.round(4).to_string())

# ---------- figures ----------
# F1 vs B, both protocols
fig, axes = plt.subplots(2, 2, figsize=(7.0, 4.6), sharex=True, sharey=True)
for i, bb in enumerate(BB):
    for j, prot in enumerate(['P1', 'P2']):
        ax = axes[i, j]
        for n in NORMS:
            g = G[(G.protocol == prot) & (G.backbone == bb) & (G.norm == n)].groupby('batch_size').test_macro_f1.agg(['mean', 'std']).reindex(BS)
            x = np.arange(4); ax.plot(x, g['mean'], marker=MK[n], color=COL[n], label=n, ms=4, lw=1.2)
            ax.fill_between(x, g['mean'] - g['std'], g['mean'] + g['std'], color=COL[n], alpha=0.15, lw=0)
        if prot == 'P1':
            g = D[(D.arm == 'frozenBN') & (D.backbone == bb)].groupby('batch_size').test_macro_f1.mean().reindex(BS)
            ax.plot(np.arange(4), g.values, marker='v', color=COL['frozenBN'], ls='--', lw=1, ms=4, label='frozen BN')
        ax.set_xticks(range(4)); ax.set_xticklabels(BS); ax.set_ylim(0.05, 0.78)
        ax.set_title(f"{BBN[bb]} --- {prot}", fontsize=8.5)
        if j == 0: ax.set_ylabel('Macro-F1')
        if i == 1: ax.set_xlabel('Batch size')
axes[0, 0].legend(ncol=5, fontsize=6.5, frameon=False, loc='lower left')
fig.tight_layout(); fig.savefig(FIG / 'f1_comparison.pdf'); plt.close(fig)

# per-seed scatter, both protocols
fig, axes = plt.subplots(2, 2, figsize=(7.0, 4.8), sharey=True)
for i, bb in enumerate(BB):
    for j, prot in enumerate(['P1', 'P2']):
        ax = axes[i, j]
        for k, n in enumerate(NORMS):
            for bi, B in enumerate(BS):
                x = G[(G.protocol == prot) & (G.backbone == bb) & (G.norm == n) & (G.batch_size == B)].sort_values('seed')
                xc = bi * 5 + k
                ax.scatter(xc + np.array([-0.25, 0, 0.25])[:len(x)], x.test_macro_f1, s=8, color=COL[n], marker=MK[n], alpha=0.6, lw=0)
                ax.scatter([xc], [x.test_macro_f1.mean()], s=26, color=COL[n], marker=MK[n], edgecolor='k', lw=0.4, label=n if bi == 0 else None)
        ax.set_xticks([bi * 5 + 1.5 for bi in range(4)]); ax.set_xticklabels([f'B={B}' for B in BS])
        ax.set_title(f"{BBN[bb]} --- {prot}", fontsize=8.5)
        if j == 0: ax.set_ylabel('Macro-F1')
axes[0, 0].legend(ncol=4, fontsize=6.5, frameon=False, loc='lower left')
fig.tight_layout(); fig.savefig(FIG / 'per_seed_scatter.pdf'); plt.close(fig)

# paired differences
fig, axes = plt.subplots(1, 2, figsize=(7.0, 2.6), sharey=True)
for ax, bb in zip(axes, BB):
    pos = 0; ticks = []; labs = []
    for prot in ['P1', 'P2']:
        piv = G[(G.protocol == prot) & (G.backbone == bb)].pivot_table(index=['batch_size', 'seed'], columns='norm', values='test_macro_f1')
        for alt in ['LN', 'GN', 'IN']:
            d = (piv.BN - piv[alt]).dropna(); jit = np.linspace(-0.18, 0.18, len(d))
            ax.scatter(pos + jit, d.values, s=10, color=COL[alt], marker=MK[alt], alpha=0.75, lw=0)
            ax.plot([pos - 0.28, pos + 0.28], [d.mean()] * 2, color='k', lw=1.2)
            ticks.append(pos); labs.append(f'{alt}\n{prot}'); pos += 1
        pos += 0.5
    ax.axhline(0, color='grey', lw=0.8, ls='--'); ax.set_xticks(ticks); ax.set_xticklabels(labs); ax.set_title(BBN[bb], fontweight='bold')
axes[0].set_ylabel('Macro-F1 difference (BN $-$ replacement)')
fig.tight_layout(); fig.savefig(FIG / 'paired_differences.pdf'); plt.close(fig)

# training curves, P1 (Dec block) — mean +- sd of train/val loss over seeds (runs have unequal length: mean over runs still running)
for bb, fn in [('resnet50', 'training_curves.pdf'), ('efficientnet_b0', 'training_curves_eff.pdf')]:
    fig, axes = plt.subplots(2, 4, figsize=(10, 4.4), sharex=True)
    for j, B in enumerate(BS):
        for n, arm in [('BN', 'BN'), ('LN', 'LN_P1'), ('GN', 'GN_P1'), ('IN', 'IN_P1')]:
            hs = [decc[k] for k in decc if k.startswith(f'{arm}__{bb}__b{B}__s')]
            for i, key in enumerate(['train_loss', 'val_loss']):
                L_ = max(len(h) for h in hs); arr = np.full((len(hs), L_), np.nan)
                for r_, h in enumerate(hs): arr[r_, :len(h)] = [e[key] for e in h]
                m = np.nanmean(arr, 0); s = np.nanstd(arr, 0); ep = np.arange(1, L_ + 1)
                axes[i, j].plot(ep, m, color=COL[n], lw=1, label=n); axes[i, j].fill_between(ep, m - s, m + s, color=COL[n], alpha=0.12, lw=0)
        axes[0, j].set_title(f'B={B}'); axes[1, j].set_xlabel('epoch')
    axes[0, 0].set_ylabel('training loss'); axes[1, 0].set_ylabel('validation loss'); axes[0, 0].legend(fontsize=6.5, frameon=False)
    fig.suptitle(f'{BBN[bb]} --- Protocol P1', fontsize=9); fig.tight_layout(); fig.savefig(FIG / fn); plt.close(fig)

# frozen vs train-mode BN, Dec block, all B
fz = D[D.arm.isin(['BN', 'frozenBN'])].groupby(['backbone', 'arm', 'batch_size']).test_macro_f1.agg(['mean', 'std']).round(3)
fz.to_csv(PAPER / 'frozen_vs_bn.csv'); print(fz.unstack('arm').to_string())
print('collapse counts (Dec P1):'); print(P1.groupby(['backbone', 'norm']).test_n_pred_classes.apply(lambda s: int((s <= 1).sum())).unstack().to_string())
print('min F1 May P2 by norm/backbone:'); print(P2.groupby(['backbone', 'norm']).test_macro_f1.min().unstack().round(3).to_string())
print('done')
