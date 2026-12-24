"""
Statistical significance analysis for one or more result folders.

    python scripts/statistical_analysis.py outputs/breakhis_binary
    python scripts/statistical_analysis.py --all outputs            # every <dataset>_<task> folder
    python scripts/statistical_analysis.py outputs/breakhis_binary --reference TBCA-CNN-FeatureMap-Quantum

Writes <results>/stats/:
    ci_per_model.csv          mean, std, 95% t-CI per model and metric (over CV folds)
    pairwise_folds.csv        reference vs every model: mean diff + 95% CI, paired t-test,
                              Wilcoxon signed-rank, Cohen's d_z, Holm-adjusted p
    pairwise_testset.csv      per-image tests on the FIXED held-out test set:
                              McNemar exact test (fold-ensemble predictions and per fold),
                              paired bootstrap 95% CI of the accuracy / AUC difference
                              (patients resampled as clusters when patient IDs exist)
    efficiency_table.csv      params, GFLOPs, latency, GPU memory, training time
    magnification_table.csv   BreakHis per-magnification accuracy (if available)
    STATS_SUMMARY.md          the same, readable, for the paper/rebuttal

Notes for the paper:
  * With 5 folds the smallest possible two-sided exact Wilcoxon p-value is
    2/2^5 = 0.0625, so it can never reach 0.05; report it, but rely on the
    paired t-test (fold level) and on the McNemar / bootstrap tests, which use
    every test image.
  * All folds evaluate on the same held-out test set and the folds are the
    same for every model (same seed), so fold-level and image-level pairing are
    both valid.
"""

from __future__ import annotations

import argparse
import glob
import json
import os
import sys
from typing import Dict, List, Optional

import numpy as np
import pandas as pd
from scipy import stats

DEFAULT_REFERENCES = ['TBCA-CNN-FeatureMap-Quantum']
FOLD_METRICS = ['Acc', 'BalAcc', 'F1', 'AUC', 'MCC', 'Sensitivity', 'Specificity', 'FNR', 'ECE', 'Brier']
LOWER_IS_BETTER = {'FNR', 'ECE', 'Brier'}
N_BOOT = 2000


# ─────────────────────────────────────────────
# Loading
# ─────────────────────────────────────────────

def load_folds(results_root: str) -> Dict[str, pd.DataFrame]:
    out = {}
    for model_dir in sorted(glob.glob(os.path.join(results_root, '*'))):
        files = sorted(glob.glob(os.path.join(model_dir, 'fold*_result.json')))
        if not files or os.path.basename(model_dir) == 'stats':
            continue
        rows = []
        for f in files:
            with open(f, encoding='utf-8') as fh:
                rows.append(json.load(fh))
        df = pd.DataFrame(rows).sort_values('Fold').reset_index(drop=True)
        out[os.path.basename(model_dir)] = df
    return out


def load_predictions(results_root: str, model: str) -> Dict[int, pd.DataFrame]:
    preds = {}
    for f in glob.glob(os.path.join(results_root, model, 'test_predictions_fold*.csv')):
        k = int(os.path.basename(f).replace('test_predictions_fold', '').replace('.csv', ''))
        preds[k] = pd.read_csv(f)
    return preds


# ─────────────────────────────────────────────
# Helpers
# ─────────────────────────────────────────────

def t_ci(x: np.ndarray, level: float = 0.95):
    x = np.asarray(x, dtype=float)
    x = x[~np.isnan(x)]
    n = len(x)
    if n == 0:
        return np.nan, np.nan, np.nan, np.nan
    mean = x.mean()
    if n == 1:
        return mean, 0.0, np.nan, np.nan
    sd = x.std(ddof=1)
    half = stats.t.ppf(0.5 + level / 2, n - 1) * sd / np.sqrt(n)
    return mean, sd, mean - half, mean + half


def holm(pvals: List[float]) -> List[float]:
    p = np.asarray(pvals, dtype=float)
    out = np.full_like(p, np.nan)
    ok = ~np.isnan(p)
    idx = np.argsort(p[ok])
    m = ok.sum()
    adj = np.empty(m)
    running = 0.0
    for rank, i in enumerate(idx):
        running = max(running, (m - rank) * p[ok][i])
        adj[i] = min(1.0, running)
    out[ok] = adj
    return out.tolist()


def mcnemar_exact(correct_a: np.ndarray, correct_b: np.ndarray):
    b = int(np.sum(correct_a & ~correct_b))   # A right, B wrong
    c = int(np.sum(~correct_a & correct_b))   # A wrong, B right
    if b + c == 0:
        return b, c, 1.0
    return b, c, float(stats.binomtest(b, b + c, 0.5).pvalue)


def _auc(labels, probs):
    from sklearn.metrics import roc_auc_score
    try:
        if probs.shape[1] == 2:
            return roc_auc_score(labels, probs[:, 1])
        return roc_auc_score(labels, probs, multi_class='ovr', average='macro')
    except ValueError:
        return np.nan


def paired_bootstrap(labels, probs_a, probs_b, clusters=None, n_boot=N_BOOT, seed=0):
    """95% CI for acc(A)-acc(B) and auc(A)-auc(B), resampling images or patient clusters."""
    rng = np.random.RandomState(seed)
    n = len(labels)
    if clusters is not None:
        uniq, inv = np.unique(clusters, return_inverse=True)
        members = [np.where(inv == g)[0] for g in range(len(uniq))]
    acc_d, auc_d = [], []
    pa, pb = probs_a.argmax(1), probs_b.argmax(1)
    for _ in range(n_boot):
        if clusters is not None:
            pick = rng.randint(0, len(members), len(members))
            idx = np.concatenate([members[g] for g in pick])
        else:
            idx = rng.randint(0, n, n)
        y = labels[idx]
        acc_d.append((pa[idx] == y).mean() - (pb[idx] == y).mean())
        if len(np.unique(y)) > 1:
            auc_d.append(_auc(y, probs_a[idx]) - _auc(y, probs_b[idx]))
    acc_d, auc_d = np.array(acc_d), np.array([v for v in auc_d if v == v])

    def summary(d):
        if len(d) == 0:
            return np.nan, np.nan, np.nan
        lo, hi = np.percentile(d, [2.5, 97.5])
        p = 2 * min((d <= 0).mean(), (d >= 0).mean())  # two-sided bootstrap p
        return float(lo), float(hi), float(min(1.0, p))
    return summary(acc_d), summary(auc_d)


# ─────────────────────────────────────────────
# Analyses
# ─────────────────────────────────────────────

def ci_table(folds: Dict[str, pd.DataFrame]) -> pd.DataFrame:
    rows = []
    for model, df in folds.items():
        for m in FOLD_METRICS:
            col = f'Test_{m}'
            if col not in df:
                continue
            mean, sd, lo, hi = t_ci(df[col].values)
            rows.append({'Model': model, 'Metric': m, 'N_Folds': int(df[col].notna().sum()),
                         'Mean': mean, 'Std': sd, 'CI95_Low': lo, 'CI95_High': hi})
    return pd.DataFrame(rows)


def pairwise_folds(folds: Dict[str, pd.DataFrame], ref: str) -> pd.DataFrame:
    rows = []
    a = folds[ref].set_index('Fold')
    for other, dfb in folds.items():
        if other == ref:
            continue
        b = dfb.set_index('Fold')
        common = a.index.intersection(b.index)
        if len(common) < 2:
            continue
        for m in FOLD_METRICS:
            col = f'Test_{m}'
            if col not in a or col not in b:
                continue
            xa, xb = a.loc[common, col].astype(float).values, b.loc[common, col].astype(float).values
            ok = ~(np.isnan(xa) | np.isnan(xb))
            xa, xb = xa[ok], xb[ok]
            if len(xa) < 2:
                continue
            d = xa - xb
            mean, sd, lo, hi = t_ci(d)
            if np.allclose(d, 0):
                t_p, w_p = 1.0, 1.0
            else:
                t_p = float(stats.ttest_rel(xa, xb).pvalue) if sd > 0 else 0.0
                try:
                    w_p = float(stats.wilcoxon(xa, xb).pvalue)
                except ValueError:
                    w_p = np.nan
            rows.append({'Reference': ref, 'Other': other, 'Metric': m, 'N_Folds': len(xa),
                         'Ref_Mean': xa.mean(), 'Other_Mean': xb.mean(), 'Mean_Diff': mean,
                         'Diff_CI95_Low': lo, 'Diff_CI95_High': hi,
                         'Cohens_dz': mean / sd if sd and sd > 0 else np.nan,
                         'Paired_t_p': t_p, 'Wilcoxon_p': w_p})
    df = pd.DataFrame(rows)
    if len(df):
        df['Paired_t_p_Holm'] = np.nan
        df['Wilcoxon_p_Holm'] = np.nan
        for m, g in df.groupby('Metric'):
            df.loc[g.index, 'Paired_t_p_Holm'] = holm(g['Paired_t_p'].tolist())
            df.loc[g.index, 'Wilcoxon_p_Holm'] = holm(g['Wilcoxon_p'].tolist())
    return df


def _stack_probs(preds: Dict[int, pd.DataFrame]):
    """(labels, mean probs over folds, {fold: probs}, patient ids) aligned by path."""
    keys = sorted(preds)
    base = preds[keys[0]][['path', 'label'] + (['patient_id'] if 'patient_id' in preds[keys[0]] else [])]
    pcols = [c for c in preds[keys[0]].columns if c.startswith('prob_')]
    per_fold = {}
    for k in keys:
        df = base[['path']].merge(preds[k], on='path', how='left')
        per_fold[k] = df[pcols].values
    mean = np.mean(np.stack(list(per_fold.values())), axis=0)
    pids = base['patient_id'].astype(str).values if 'patient_id' in base else None
    return base['label'].values.astype(int), mean, per_fold, pids, base['path'].values


def pairwise_testset(results_root: str, models: List[str], ref: str) -> pd.DataFrame:
    ref_preds = load_predictions(results_root, ref)
    if not ref_preds:
        return pd.DataFrame()
    y, pa_mean, pa_fold, pids, paths = _stack_probs(ref_preds)
    clusters = pids if pids is not None and len(np.unique(pids)) < 0.9 * len(pids) else None
    rows = []
    for other in models:
        if other == ref:
            continue
        op = load_predictions(results_root, other)
        if not op:
            continue
        yb, pb_mean, pb_fold, _, paths_b = _stack_probs(op)
        if len(yb) != len(y) or not np.array_equal(np.sort(paths), np.sort(paths_b)):
            print(f"  ⚠ {other}: test set differs from {ref} — image-level tests skipped")
            continue
        order = pd.Series(range(len(paths_b)), index=paths_b).loc[paths].values
        pb_mean = pb_mean[order]
        pb_fold = {k: v[order] for k, v in pb_fold.items()}

        ca, cb = pa_mean.argmax(1) == y, pb_mean.argmax(1) == y
        b, c, p_ens = mcnemar_exact(ca, cb)
        fold_p = [mcnemar_exact(pa_fold[k].argmax(1) == y, pb_fold[k].argmax(1) == y)[2]
                  for k in sorted(set(pa_fold) & set(pb_fold))]
        (acc_lo, acc_hi, acc_p), (auc_lo, auc_hi, auc_p) = paired_bootstrap(y, pa_mean, pb_mean, clusters)
        rows.append({
            'Reference': ref, 'Other': other, 'N_Test_Images': len(y),
            'Bootstrap_Unit': 'patient' if clusters is not None else 'image',
            'Ref_EnsAcc': ca.mean(), 'Other_EnsAcc': cb.mean(), 'EnsAcc_Diff': ca.mean() - cb.mean(),
            'Ref_EnsAUC': _auc(y, pa_mean), 'Other_EnsAUC': _auc(y, pb_mean),
            'McNemar_RefOnlyCorrect': b, 'McNemar_OtherOnlyCorrect': c, 'McNemar_p_Ensemble': p_ens,
            'McNemar_p_PerFold_Median': float(np.median(fold_p)) if fold_p else np.nan,
            'McNemar_Folds_p<0.05': int(np.sum(np.array(fold_p) < 0.05)) if fold_p else 0,
            'AccDiff_Boot_CI95_Low': acc_lo, 'AccDiff_Boot_CI95_High': acc_hi, 'AccDiff_Boot_p': acc_p,
            'AUCDiff_Boot_CI95_Low': auc_lo, 'AUCDiff_Boot_CI95_High': auc_hi, 'AUCDiff_Boot_p': auc_p,
        })
    df = pd.DataFrame(rows)
    if len(df):
        df['McNemar_p_Ensemble_Holm'] = holm(df['McNemar_p_Ensemble'].tolist())
    return df


def efficiency_table(results_root: str) -> pd.DataFrame:
    path = os.path.join(results_root, 'comparison.csv')
    if not os.path.exists(path):
        return pd.DataFrame()
    df = pd.read_csv(path)
    cols = ['Model', 'Total_Params', 'GFLOPs', 'Mean_Inference_ms', 'Max_GPU_Mem_GB',
            'Mean_Sec_Per_Epoch', 'Total_Time_s', 'Mean_Acc', 'Mean_AUC']
    return df[[c for c in cols if c in df.columns]].sort_values('Total_Params')


def magnification_table(results_root: str) -> pd.DataFrame:
    path = os.path.join(results_root, 'comparison.csv')
    if not os.path.exists(path):
        return pd.DataFrame()
    df = pd.read_csv(path)
    cols = ['Model'] + [f'{s}_{m}_{mag}' for m in ('Acc', 'AUC') for mag in ('40X', '100X', '200X', '400X')
                        for s in ('Mean', 'Std')]
    cols = [c for c in cols if c in df.columns]
    return df[cols] if len(cols) > 1 else pd.DataFrame()


# ─────────────────────────────────────────────
# Report
# ─────────────────────────────────────────────

def _md_table(df: pd.DataFrame) -> str:
    try:
        return df.to_markdown(index=False, floatfmt='.4g')
    except ImportError:  # 'tabulate' not installed
        return '```\n' + df.to_string(index=False) + '\n```'


def _fmt_p(p):
    if p != p:
        return 'n/a'
    return '<0.001' if p < 0.001 else f'{p:.3f}'


def write_markdown(out_dir, results_root, ci, pw, pt, eff, mag, refs):
    lines = [f"# Statistical analysis — `{os.path.basename(results_root.rstrip('/'))}`", '',
             'All folds are evaluated on the same patient-disjoint held-out test set; folds are identical '
             'across models. Fold-level tests pair fold k of each model. Image-level tests use every test '
             'image (fold-ensemble = mean probability of the 5 fold models).', '',
             '> With 5 folds the smallest attainable two-sided exact Wilcoxon p is 0.0625.', '']
    if len(ci):
        lines += ['## Accuracy and AUC, mean ± sd [95% CI] over folds', '',
                  '| Model | Accuracy | AUC | MCC | ECE |', '|---|---|---|---|---|']
        for model, g in ci.groupby('Model'):
            g = g.set_index('Metric')

            def cell(m):
                if m not in g.index:
                    return 'n/a'
                r = g.loc[m]
                return f"{r.Mean:.4f} ± {r.Std:.4f} [{r.CI95_Low:.4f}, {r.CI95_High:.4f}]"
            lines.append(f"| {model} | {cell('Acc')} | {cell('AUC')} | {cell('MCC')} | {cell('ECE')} |")
        lines.append('')
    for ref in refs:
        sub = pw[pw['Reference'] == ref] if len(pw) else pw
        if len(sub):
            lines += [f'## {ref} vs others — fold level (accuracy)', '',
                      '| Other | Δ mean | 95% CI of Δ | paired t p (Holm) | Wilcoxon p | d_z |',
                      '|---|---|---|---|---|---|']
            for _, r in sub[sub['Metric'] == 'Acc'].sort_values('Mean_Diff').iterrows():
                lines.append(f"| {r.Other} | {r.Mean_Diff:+.4f} | [{r.Diff_CI95_Low:+.4f}, {r.Diff_CI95_High:+.4f}] | "
                             f"{_fmt_p(r.Paired_t_p)} ({_fmt_p(r.Paired_t_p_Holm)}) | {_fmt_p(r.Wilcoxon_p)} | "
                             f"{r.Cohens_dz:.2f} |")
            lines.append('')
        sub = pt[pt['Reference'] == ref] if len(pt) else pt
        if len(sub):
            lines += [f'## {ref} vs others — image level on the held-out test set', '',
                      '| Other | Ens. acc Δ | McNemar p (Holm) | folds with p<0.05 | bootstrap 95% CI acc Δ | AUC Δ CI |',
                      '|---|---|---|---|---|---|']
            for _, r in sub.sort_values('EnsAcc_Diff').iterrows():
                lines.append(f"| {r.Other} | {r.EnsAcc_Diff:+.4f} | {_fmt_p(r.McNemar_p_Ensemble)} "
                             f"({_fmt_p(r.McNemar_p_Ensemble_Holm)}) | {r['McNemar_Folds_p<0.05']} | "
                             f"[{r.AccDiff_Boot_CI95_Low:+.4f}, {r.AccDiff_Boot_CI95_High:+.4f}] | "
                             f"[{r.AUCDiff_Boot_CI95_Low:+.4f}, {r.AUCDiff_Boot_CI95_High:+.4f}] |")
            lines += ['', f"Bootstrap unit: {sub['Bootstrap_Unit'].iloc[0]} ({N_BOOT} resamples).", '']
    if len(eff):
        lines += ['## Efficiency', '', _md_table(eff), '']
    if len(mag):
        lines += ['## Per-magnification', '', _md_table(mag), '']
    with open(os.path.join(out_dir, 'STATS_SUMMARY.md'), 'w', encoding='utf-8') as fh:
        fh.write('\n'.join(lines))


def analyse(results_root: str, references: Optional[List[str]] = None) -> Optional[str]:
    folds = load_folds(results_root)
    if not folds:
        print(f"  (no fold results in {results_root})")
        return None
    out_dir = os.path.join(results_root, 'stats')
    os.makedirs(out_dir, exist_ok=True)
    refs = [r for r in (references or DEFAULT_REFERENCES) if r in folds]
    if not refs:  # fall back to the model with the best mean accuracy
        best = max(folds, key=lambda m: folds[m]['Test_Acc'].mean() if 'Test_Acc' in folds[m] else -1)
        refs = [best]

    ci = ci_table(folds)
    pw = pd.concat([pairwise_folds(folds, r) for r in refs], ignore_index=True) if refs else pd.DataFrame()
    pt = pd.concat([pairwise_testset(results_root, list(folds), r) for r in refs], ignore_index=True)
    eff, mag = efficiency_table(results_root), magnification_table(results_root)

    ci.to_csv(os.path.join(out_dir, 'ci_per_model.csv'), index=False)
    pw.to_csv(os.path.join(out_dir, 'pairwise_folds.csv'), index=False)
    pt.to_csv(os.path.join(out_dir, 'pairwise_testset.csv'), index=False)
    if len(eff):
        eff.to_csv(os.path.join(out_dir, 'efficiency_table.csv'), index=False)
    if len(mag):
        mag.to_csv(os.path.join(out_dir, 'magnification_table.csv'), index=False)
    write_markdown(out_dir, results_root, ci, pw, pt, eff, mag, refs)
    print(f"  ✓ statistics written to {out_dir} (reference: {', '.join(refs)})")
    return out_dir


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('results', nargs='*', help='result folders, e.g. outputs/breakhis_binary')
    ap.add_argument('--all', metavar='OUTPUT_DIR', help='analyse every <dataset>_<task> folder in OUTPUT_DIR')
    ap.add_argument('--reference', nargs='+', default=None, help='reference model display name(s)')
    args = ap.parse_args()
    roots = list(args.results)
    if args.all:
        roots += [d for d in sorted(glob.glob(os.path.join(args.all, '*')))
                  if os.path.isdir(d) and not os.path.basename(d).startswith('_')]
    if not roots:
        ap.error('give at least one results folder or --all')
    for r in roots:
        print(f"\n▶ {r}")
        try:
            analyse(r, args.reference)
        except Exception as exc:  # one broken folder must not stop the rest
            import traceback
            traceback.print_exc()
            print(f"  ✗ {r}: {exc}")


if __name__ == '__main__':
    sys.exit(main())
