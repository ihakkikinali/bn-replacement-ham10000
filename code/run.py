# -*- coding: utf-8 -*-
"""
Revision experiments for:
  "Replacing Batch Normalization in BN-Pretrained CNNs under Small-Batch
   Fine-Tuning: A Two-Protocol Study on HAM10000 Skin-Lesion Classification"

One job = (arm, backbone, batch size, seed). Every job writes
  results/<key>.json   final test metrics + run metadata
  curves/<key>.json    per-epoch log (loss, val metrics, grad norm, AMP scale, non-finite steps)
  preds/<key>.npz      test-set softmax probabilities (float32), labels, image ids
The training recipe is identical to the original study (AdamW 1e-4, wd 1e-4,
cosine T_max=30 epochs, max 30 epochs, early stopping on val macro-F1 with
patience 5, best-validation checkpoint restored before testing, 224x224,
flip/rotation(15)/colour-jitter(0.1), WeightedRandomSampler with replacement and
num_samples = |train|, fp16 autocast) unless an arm changes one factor explicitly.

Usage (inside the Kaggle notebook):
  python run.py --worker 0 --nworkers 2 --deadline <unix time>
"""
import os, sys, json, time, math, random, argparse, hashlib, traceback, gc
from pathlib import Path
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader, WeightedRandomSampler
from torchvision import models, transforms
from PIL import Image
from sklearn.metrics import f1_score, accuracy_score, roc_auc_score

OUT = Path(os.environ.get('REV_OUT', '/kaggle/working/rev_out'))
CACHE = Path(os.environ.get('REV_CACHE', '/kaggle/tmp/ham224.npy'))
META = Path(os.environ.get('REV_META', '/kaggle/tmp/meta_split.csv'))
TEST_MODE = os.environ.get('REV_TEST', '0') == '1'   # local CPU smoke test

CLASSES = ['akiec', 'bcc', 'bkl', 'df', 'mel', 'nv', 'vasc']
K = len(CLASSES)
BASE = dict(lr=1e-4, wd=1e-4, epochs=30, patience=5, amp=True,
            sampler='weighted', bn_mode='train', init='P1', gn_groups=8)
IMNET_MEAN = [0.485, 0.456, 0.406]
IMNET_STD = [0.229, 0.224, 0.225]

# ----------------------------------------------------------------------------
# Arms. "init" means: P1 = copy pretrained BN gamma/beta into the replacement
# layer; P2 = default gamma=1, beta=0. For BN arms: 'keep' = untouched
# pretrained BN; 'reset_affine' = gamma=1, beta=0 (BN analogue of P2), running
# statistics kept; 'reset_stats' = running_mean=0, running_var=1, affine kept.
# ----------------------------------------------------------------------------
B_ALL = [4, 8, 16, 32]
BB = ['resnet50', 'efficientnet_b0']
S3 = [0, 1, 2]
ARMS = [
    # --- priority 1: requested by both reviewers ---
    dict(arm='frozenBN',    norm='BN', init='keep', bn_mode='frozen', B=B_ALL, prio=1),
    dict(arm='BN',          norm='BN', init='keep', B=[4, 32], prio=1),
    dict(arm='GN_P1',       norm='GN', init='P1', B=[4], prio=1),
    dict(arm='IN_P1',       norm='IN', init='P1', B=[4], prio=1),
    dict(arm='LN_P1',       norm='LN', init='P1', B=[4], prio=1),
    # LN collapse diagnosis on EfficientNet-B0 (0.115 cell = B16), AMP vs FP32
    dict(arm='LN_P1_fp32',  norm='LN', init='P1', amp=False, B=[4, 16], backbones=['efficientnet_b0'], prio=1),
    dict(arm='LN_P1',       norm='LN', init='P1', B=[16], backbones=['efficientnet_b0'], prio=1),
    # --- priority 3: mechanism ablations for BN (R1) ---
    dict(arm='BN_resetAffine', norm='BN', init='reset_affine', B=[4, 32], prio=3),
    dict(arm='BN_resetStats',  norm='BN', init='reset_stats', B=[4], prio=3),
    # --- priority 4: optimisation-budget confound (R1, R2) ---
    # square-root LR scaling for Adam-type optimisers, B=32 as reference:
    # lr(4) = 1e-4 * sqrt(4/32)
    dict(arm='BN_lrSqrt',    norm='BN', init='keep', lr=1e-4 * math.sqrt(4 / 32), B=[4], prio=4),
    dict(arm='GN_P1_lrSqrt', norm='GN', init='P1',   lr=1e-4 * math.sqrt(4 / 32), B=[4], prio=4),
    dict(arm='IN_P1_lrSqrt', norm='IN', init='P1',   lr=1e-4 * math.sqrt(4 / 32), B=[4], prio=4),
    # --- priority 5: sampler sensitivity (R1, R2) ---
    dict(arm='BN_cwloss',    norm='BN', init='keep', sampler='shuffle_cwloss', B=[4], prio=5),
    dict(arm='IN_P1_cwloss', norm='IN', init='P1',   sampler='shuffle_cwloss', B=[4], prio=5),
    # --- priority 2: complete P1 grid (B=8,16,32) with saved predictions and logs ---
    dict(arm='BN',    norm='BN', init='keep', B=[8, 16], prio=2),   # BN reference for the re-run P1 grid
    dict(arm='GN_P1', norm='GN', init='P1', B=[8, 16, 32], prio=2),
    dict(arm='IN_P1', norm='IN', init='P1', B=[8, 16, 32], prio=2),
    dict(arm='LN_P1', norm='LN', init='P1', B=[8, 32], prio=2),
    dict(arm='LN_P1', norm='LN', init='P1', B=[8, 16, 32], backbones=['resnet50'], prio=2),
]


def job_list():
    jobs, seen = [], set()
    for a in ARMS:
        for B in a['B']:
            for bb in a.get('backbones', BB):
                for s in a.get('seeds', S3):
                    cfg = dict(BASE)
                    cfg.update({k: v for k, v in a.items() if k not in ('B', 'backbones', 'seeds')})
                    cfg.update(backbone=bb, batch_size=B, seed=s)
                    key = f"{cfg['arm']}__{bb}__b{B}__s{s}"
                    if key in seen:
                        continue
                    seen.add(key)
                    cfg['key'] = key
                    jobs.append(cfg)
    # stable order: priority, then small batches first (slowest), then backbone, seed
    jobs.sort(key=lambda c: (c['prio'], 0 if c['batch_size'] == 4 else 1, c['arm'], c['backbone'], c['batch_size'], c['seed']))
    return jobs


# ----------------------------------------------------------------------------
# Data
# ----------------------------------------------------------------------------
class CachedDS(Dataset):
    """Images were resized to 224x224 once (identical to the original
    Resize((224,224)) first step), so the remaining transforms are unchanged."""
    def __init__(self, arr, idx, labels, tf):
        self.arr, self.idx, self.labels, self.tf = arr, np.asarray(idx), np.asarray(labels), tf

    def __len__(self):
        return len(self.idx)

    def __getitem__(self, i):
        img = Image.fromarray(np.asarray(self.arr[self.idx[i]]))
        return self.tf(img), int(self.labels[i])


def make_tfs():
    train_tf = transforms.Compose([
        transforms.RandomHorizontalFlip(p=0.5),
        transforms.RandomRotation(15),
        transforms.ColorJitter(brightness=0.1, contrast=0.1, saturation=0.1),
        transforms.ToTensor(),
        transforms.Normalize(IMNET_MEAN, IMNET_STD),
    ])
    eval_tf = transforms.Compose([transforms.ToTensor(), transforms.Normalize(IMNET_MEAN, IMNET_STD)])
    return train_tf, eval_tf


# ----------------------------------------------------------------------------
# Model
# ----------------------------------------------------------------------------
def build_model(cfg):
    bb = cfg['backbone']
    if bb == 'resnet50':
        w = None if TEST_MODE else models.ResNet50_Weights.IMAGENET1K_V2
        m = models.resnet50(weights=w)
        m.fc = nn.Linear(m.fc.in_features, K)
    elif bb == 'efficientnet_b0':
        w = None if TEST_MODE else models.EfficientNet_B0_Weights.IMAGENET1K_V1
        m = models.efficientnet_b0(weights=w)
        m.classifier[1] = nn.Linear(m.classifier[1].in_features, K)
    else:
        raise ValueError(bb)

    norm, init = cfg['norm'], cfg['init']
    if norm == 'BN':
        for mod in m.modules():
            if isinstance(mod, nn.BatchNorm2d):
                with torch.no_grad():
                    if init == 'reset_affine':
                        mod.weight.fill_(1.0); mod.bias.zero_()
                    elif init == 'reset_stats':
                        mod.running_mean.zero_(); mod.running_var.fill_(1.0); mod.num_batches_tracked.zero_()
        return m

    def rep(module):
        for name, child in module.named_children():
            if isinstance(child, nn.BatchNorm2d):
                C = child.num_features
                if norm == 'LN':
                    new = nn.GroupNorm(1, C, affine=True)  # default eps=1e-5, as in the original study
                elif norm == 'GN':
                    g = cfg['gn_groups']
                    assert C % g == 0, (C, g)
                    new = nn.GroupNorm(g, C, affine=True)
                elif norm == 'IN':
                    new = nn.InstanceNorm2d(C, affine=True, track_running_stats=False)
                else:
                    raise ValueError(norm)
                if init == 'P1':
                    with torch.no_grad():
                        new.weight.copy_(child.weight); new.bias.copy_(child.bias)
                setattr(module, name, new)
            else:
                rep(child)
    rep(m)
    assert not any(isinstance(x, nn.BatchNorm2d) for x in m.modules())
    return m


def set_bn_mode(model, mode):
    if mode == 'frozen':
        for mod in model.modules():
            if isinstance(mod, nn.BatchNorm2d):
                mod.eval()   # use (and do not update) running statistics; affine stays trainable


# ----------------------------------------------------------------------------
# Metrics
# ----------------------------------------------------------------------------
def ece_equal_mass(probs, labels, n_bins=15):
    """Top-label ECE with equal-mass (adaptive) bins, identical to the original study."""
    conf = probs.max(1); pred = probs.argmax(1); corr = (pred == labels).astype(float)
    o = np.argsort(conf); conf, corr = conf[o], corr[o]
    N = len(conf); bs = N // n_bins; e = 0.0
    for b in range(n_bins):
        lo = b * bs; hi = (b + 1) * bs if b < n_bins - 1 else N
        if hi > lo:
            e += (hi - lo) / N * abs(corr[lo:hi].mean() - conf[lo:hi].mean())
    return float(e)


@torch.no_grad()
def evaluate(model, loader, dev, amp):
    model.eval()
    crit = nn.CrossEntropyLoss(reduction='sum')
    L, Y, tot = [], [], 0.0
    for x, y in loader:
        x, y = x.to(dev, non_blocking=True), y.to(dev, non_blocking=True)
        with torch.autocast('cuda', dtype=torch.float16, enabled=amp and dev.type == 'cuda'):
            lo = model(x)
        lo = lo.float()
        tot += crit(lo, y).item()
        L.append(lo.cpu().numpy()); Y.append(y.cpu().numpy())
    lo = np.concatenate(L); y = np.concatenate(Y)
    finite = bool(np.isfinite(lo).all())
    lo = np.nan_to_num(lo, nan=0.0, posinf=1e4, neginf=-1e4)
    p = np.exp(lo - lo.max(1, keepdims=True)); p /= p.sum(1, keepdims=True)
    pred = p.argmax(1)
    out = dict(loss=tot / len(y), accuracy=float(accuracy_score(y, pred)),
               macro_f1=float(f1_score(y, pred, average='macro', labels=list(range(K)), zero_division=0)),
               ece=ece_equal_mass(p, y), finite_logits=finite,
               n_pred_classes=int(len(np.unique(pred))))
    try:
        out['auroc'] = float(roc_auc_score(y, p, multi_class='ovr', average='macro', labels=list(range(K))))
    except Exception:
        out['auroc'] = float('nan')
    return out, p, y


@torch.no_grad()
def bn_stat_divergence(model, loader, dev, n_batches=20):
    """For train-mode BN: mean over layers/channels of |mu_batch - mu_run|/sqrt(var_run)
    and |log(var_batch/var_run)|, measured on n_batches training mini-batches of the
    run's batch size, with the final (best-val) model. Answers R2's suggestion to
    report the batch-vs-running-statistic divergence by layer and batch size."""
    bns = [m for m in model.modules() if isinstance(m, nn.BatchNorm2d)]
    if not bns:
        return None
    acc = {i: [0.0, 0.0, 0] for i in range(len(bns))}
    hooks = []
    for i, m in enumerate(bns):
        def h(mod, inp, out, i=i):
            x = inp[0].float()
            mu = x.mean((0, 2, 3)); var = x.var((0, 2, 3), unbiased=False)
            rm, rv = mod.running_mean.float(), mod.running_var.float()
            acc[i][0] += ((mu - rm).abs() / (rv + mod.eps).sqrt()).mean().item()
            acc[i][1] += ((var + mod.eps) / (rv + mod.eps)).log().abs().mean().item()
            acc[i][2] += 1
        hooks.append(m.register_forward_hook(h))
    model.eval()
    for j, (x, _) in enumerate(loader):
        if j >= n_batches:
            break
        model(x.to(dev))
    for hk in hooks:
        hk.remove()
    per_layer = [(a[0] / max(a[2], 1), a[1] / max(a[2], 1)) for a in acc.values()]
    return dict(mean_dev=float(np.mean([p[0] for p in per_layer])),
                logvar_dev=float(np.mean([p[1] for p in per_layer])),
                per_layer_mean_dev=[round(p[0], 4) for p in per_layer],
                per_layer_logvar_dev=[round(p[1], 4) for p in per_layer])


# ----------------------------------------------------------------------------
# Training
# ----------------------------------------------------------------------------
def seed_all(s):
    random.seed(s); np.random.seed(s); torch.manual_seed(s); torch.cuda.manual_seed_all(s)


def train_job(cfg, data, dev, log):
    seed_all(cfg['seed'])
    arr, meta = data
    tr = meta[meta.split == 'train']; va = meta[meta.split == 'val']; te = meta[meta.split == 'test']
    train_tf, eval_tf = make_tfs()
    tr_ds = CachedDS(arr, tr.row.values, tr.label.values, train_tf)
    va_ds = CachedDS(arr, va.row.values, va.label.values, eval_tf)
    te_ds = CachedDS(arr, te.row.values, te.label.values, eval_tf)

    counts = np.bincount(tr.label.values, minlength=K)
    g = torch.Generator(); g.manual_seed(cfg['seed'])
    nw = int(os.environ.get('REV_WORKERS', '2'))
    common = dict(num_workers=nw, pin_memory=dev.type == 'cuda', persistent_workers=nw > 0)
    if cfg['sampler'] == 'weighted':
        w = (1.0 / counts)[tr.label.values]
        sampler = WeightedRandomSampler(torch.as_tensor(w, dtype=torch.double), num_samples=len(w),
                                        replacement=True, generator=g)
        tl = DataLoader(tr_ds, batch_size=cfg['batch_size'], sampler=sampler, generator=g, **common)
        crit = nn.CrossEntropyLoss()
    else:  # shuffled sampling + class-weighted loss, weights N/(K n_y)
        tl = DataLoader(tr_ds, batch_size=cfg['batch_size'], shuffle=True, generator=g, **common)
        cw = torch.tensor(len(tr) / (K * counts), dtype=torch.float32, device=dev)
        crit = nn.CrossEntropyLoss(weight=cw)
    vl = DataLoader(va_ds, batch_size=64, shuffle=False, **common)
    te_l = DataLoader(te_ds, batch_size=64, shuffle=False, **common)

    model = build_model(cfg).to(dev)
    opt = torch.optim.AdamW(model.parameters(), lr=cfg['lr'], weight_decay=cfg['wd'])
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=cfg['epochs'])
    amp = cfg['amp'] and dev.type == 'cuda'
    scaler = torch.amp.GradScaler('cuda', enabled=amp)

    best, best_state, bad, hist, steps = -1.0, None, 0, [], 0
    max_ep = 2 if TEST_MODE else cfg['epochs']
    t0 = time.time()
    for ep in range(max_ep):
        model.train(); set_bn_mode(model, cfg['bn_mode'])
        losses, gnorms, nonfinite = [], [], 0
        for bi, (x, y) in enumerate(tl):
            if TEST_MODE and bi >= 3:
                break
            x, y = x.to(dev, non_blocking=True), y.to(dev, non_blocking=True)
            opt.zero_grad(set_to_none=True)
            with torch.autocast('cuda', dtype=torch.float16, enabled=amp):
                loss = crit(model(x), y)
            scaler.scale(loss).backward()
            scaler.unscale_(opt)
            gn = torch.nn.utils.clip_grad_norm_(model.parameters(), float('inf'))  # measure only, no clipping
            gnf = float(gn)
            if not math.isfinite(gnf) or not math.isfinite(loss.item()):
                nonfinite += 1
            else:
                gnorms.append(gnf)
            scaler.step(opt); scaler.update(); steps += 1
            losses.append(loss.item())
        sched.step()
        fl = [l for l in losses if math.isfinite(l)]
        vm, _, _ = evaluate(model, vl, dev, amp)
        hist.append(dict(epoch=ep + 1, train_loss=float(np.mean(fl)) if fl else float('nan'),
                         train_loss_nonfinite_steps=nonfinite, steps=len(losses),
                         grad_norm_mean=float(np.mean(gnorms)) if gnorms else float('nan'),
                         grad_norm_max=float(np.max(gnorms)) if gnorms else float('nan'),
                         amp_scale=float(scaler.get_scale()) if amp else None,
                         lr=float(opt.param_groups[0]['lr']),
                         val_loss=vm['loss'], val_acc=vm['accuracy'], val_f1=vm['macro_f1'],
                         val_auroc=vm['auroc'], val_n_pred_classes=vm['n_pred_classes'],
                         elapsed=time.time() - t0))
        log(f"  ep{ep + 1:02d} loss={hist[-1]['train_loss']:.4f} vF1={vm['macro_f1']:.4f} "
            f"gn={hist[-1]['grad_norm_mean']:.2f} nonfin={nonfinite} ({time.time() - t0:.0f}s)")
        if vm['macro_f1'] > best + 1e-6:
            best, bad = vm['macro_f1'], 0
            best_state = {k: v.detach().clone() for k, v in model.state_dict().items()}
            best_ep = ep + 1
        else:
            bad += 1
            if bad >= cfg['patience']:
                break
    model.load_state_dict(best_state)
    tm, probs, labels = evaluate(model, te_l, dev, amp)

    div = None
    if cfg['norm'] == 'BN':
        dl = DataLoader(tr_ds, batch_size=cfg['batch_size'], shuffle=True,
                        generator=torch.Generator().manual_seed(1234), num_workers=nw)
        div = bn_stat_divergence(model, dl, dev, n_batches=3 if TEST_MODE else 20)

    res = dict(cfg)
    res.update(epochs_run=len(hist), best_epoch=best_ep, optimizer_steps=steps,
               steps_per_epoch=math.ceil(len(tr) / cfg['batch_size']),
               best_val_f1=best, test_loss=tm['loss'], test_accuracy=tm['accuracy'],
               test_macro_f1=tm['macro_f1'], test_auroc=tm['auroc'], test_ece=tm['ece'],
               test_finite_logits=tm['finite_logits'], test_n_pred_classes=tm['n_pred_classes'],
               final_train_loss=hist[-1]['train_loss'],
               total_nonfinite_steps=int(sum(h['train_loss_nonfinite_steps'] for h in hist)),
               bn_stat_divergence=div, elapsed_sec=time.time() - t0,
               torch=torch.__version__, gpu=torch.cuda.get_device_name(0) if dev.type == 'cuda' else 'cpu',
               timestamp=time.strftime('%Y-%m-%dT%H:%M:%S'))
    return res, hist, probs, labels


def load_data():
    meta = pd.read_csv(META)
    arr = np.load(CACHE, mmap_mode='r')
    assert len(arr) == len(meta)
    return arr, meta


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--worker', type=int, default=0)
    ap.add_argument('--nworkers', type=int, default=1)
    ap.add_argument('--deadline', type=float, default=1e18)
    ap.add_argument('--maxprio', type=int, default=99)
    ap.add_argument('--only', type=str, default='')
    a = ap.parse_args()
    for d in ['results', 'curves', 'preds', 'claims', 'logs', 'errors']:
        (OUT / d).mkdir(parents=True, exist_ok=True)
    logf = open(OUT / 'logs' / f'worker{a.worker}.log', 'a')

    def log(s):
        line = time.strftime('%H:%M:%S ') + s
        print(line, flush=True); logf.write(line + '\n'); logf.flush()

    dev = torch.device('cuda:0' if torch.cuda.is_available() else 'cpu')
    if dev.type == 'cuda':
        log(f"worker {a.worker}: {torch.cuda.get_device_name(0)} torch {torch.__version__}")
    data = load_data()
    jobs = [j for j in job_list() if j['prio'] <= a.maxprio and (not a.only or a.only in j['key'])]
    # rough per-job minutes on a T4, used only to avoid starting jobs that cannot finish
    est = lambda j: (35 if j['batch_size'] == 4 else 22 if j['batch_size'] == 8 else 15) * (1.6 if not j['amp'] else 1.0)
    for j in jobs:
        key = j['key']
        if (OUT / 'results' / f'{key}.json').exists():
            continue
        if time.time() + est(j) * 60 > a.deadline:
            continue
        try:  # atomic claim so two GPUs never run the same job
            fd = os.open(OUT / 'claims' / key, os.O_CREAT | os.O_EXCL | os.O_WRONLY); os.close(fd)
        except FileExistsError:
            continue
        log(f"START {key}")
        try:
            res, hist, probs, labels = train_job(j, data, dev, log)
            ids = data[1][data[1].split == 'test'].image_id.values
            np.savez_compressed(OUT / 'preds' / f'{key}.npz', probs=probs.astype(np.float32),
                                labels=labels.astype(np.int8), image_id=ids)
            json.dump(hist, open(OUT / 'curves' / f'{key}.json', 'w'))
            json.dump(res, open(OUT / 'results' / f'{key}.json', 'w'), indent=1)
            log(f"DONE  {key} F1={res['test_macro_f1']:.4f} acc={res['test_accuracy']:.4f} "
                f"ep={res['epochs_run']} best={res['best_epoch']} ({res['elapsed_sec'] / 60:.1f} min)")
        except Exception:
            tb = traceback.format_exc()
            log(f"FAIL  {key}\n{tb}")
            open(OUT / 'errors' / f'{key}.txt', 'w').write(tb)
            os.remove(OUT / 'claims' / key)
        finally:
            gc.collect()
            if dev.type == 'cuda':
                torch.cuda.empty_cache()
    log('worker finished')


if __name__ == '__main__':
    main()
