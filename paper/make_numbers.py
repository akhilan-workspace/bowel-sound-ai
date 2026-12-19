"""Write numbers.tex (LaTeX macros) and the paper figure from the phase 3 result CSVs.

Every number in main.tex comes from here, so re-running this after a new Kaggle run updates the paper.
Usage: python make_numbers.py <phase3/results dir> [--clips N --subjects N --events N --run "label"]
"""
import argparse, os
import numpy as np, pandas as pd

p = argparse.ArgumentParser()
p.add_argument('results')
p.add_argument('--clips', type=int, required=True)      # Warsaw clips used (from the run log)
p.add_argument('--subjects', type=int, required=True)   # Warsaw subjects used
p.add_argument('--events', type=int, required=True)     # Warsaw events used
p.add_argument('--run', default='')
p.add_argument('--out', default=os.path.dirname(os.path.abspath(__file__)))
A = p.parse_args()
R = A.results
M = {'lgbm': 'Lgbm', 'crnn': 'Crnn', 'cnn14': 'Cnn', 'hubert': 'Hub'}
N = {}

def f3(x): return f'{x:.3f}'
def f1(x): return f'{x:.1f}'

# ---------------------------------------------------------------- internal
ci = pd.read_csv(os.path.join(R, 'internal_pooled_ci.csv'))
g = ci[ci.protocol == 'grouped']
assert (g.n_clips == A.clips).all(), f'clip count mismatch: {g.n_clips.unique()} vs {A.clips}'
N['NClips'], N['NSubj'], N['NEvents'] = str(A.clips), str(A.subjects), f'{A.events:,}'.replace(',', '{,}')
for m, k in M.items():
    gm = g[g.model == m]
    N[f'IntF{k}'] = f3(gm.event_f1.mean()); N[f'IntLo{k}'] = f3(gm.event_f1_lo.mean()); N[f'IntHi{k}'] = f3(gm.event_f1_hi.mean())
    N[f'IntAuc{k}'] = f3(gm.frame_auroc.mean())
    N[f'RandF{k}'] = f3(ci[(ci.model == m) & (ci.protocol == 'random')].event_f1.iloc[0])
    N[f'OffF{k}'] = f3(ci[(ci.model == m) & (ci.protocol == 'official')].event_f1.iloc[0])
other = ci[ci.protocol != 'grouped'].event_f1
N['LeakyMin'], N['LeakyMax'] = f3(other.min()), f3(other.max()); N['LeakySpread'] = f'{other.max() - other.min():.2f}'

pc = pd.read_csv(os.path.join(R, 'paired_comparisons.csv'))
cc = pc[pc.comparison == 'cnn14 - crnn']
N['CnnCrnnMin'], N['CnnCrnnMax'] = f3(cc.delta_f1.min()), f3(cc.delta_f1.max())
N['CnnCrnnSig'] = str(int(((cc.lo > 0) | (cc.hi < 0)).sum())); N['CnnCrnnN'] = str(len(cc))
for m, k in M.items():
    r = pc[pc.comparison.str.startswith(m + ':')]
    if len(r): N[f'Infl{k}'] = f3(r.delta_f1.iloc[0]); N[f'InflLo{k}'] = f3(r.lo.iloc[0]); N[f'InflHi{k}'] = f3(r.hi.iloc[0])

# ---------------------------------------------------------------- external zero-shot
e = pd.read_csv(os.path.join(R, 'external.csv'))
per_seed = e.groupby(['model', 'seed'])[['event_f1', 'event_recall', 'event_precision', 'segment_f1', 'fa_per_min', 'frame_auroc']].mean()
for m, k in M.items():
    s = per_seed.loc[m]
    N[f'ExtF{k}'] = f3(s.event_f1.mean()); N[f'ExtFsd{k}'] = f3(s.event_f1.std())
    N[f'ExtRec{k}'] = f3(s.event_recall.mean()); N[f'ExtPrec{k}'] = f3(s.event_precision.mean())
    N[f'ExtSeg{k}'] = f3(s.segment_f1.mean()); N[f'ExtFa{k}'] = f1(s.fa_per_min.mean()); N[f'ExtAuc{k}'] = f3(s.frame_auroc.mean())
    N[f'ExtThr{k}'] = f'{e[e.model == m].threshold.median():.3g}'
auc = per_seed.frame_auroc.groupby('model').mean()
N['ExtAucMin'], N['ExtAucMax'] = f3(auc.min()), f3(auc.max()); N['AucSpread'] = f'{auc.max() - auc.min():.2f}'
ef = per_seed.event_f1.groupby('model').mean(); N['ExtFSpread'] = f'{ef.max() - ef.min():.2f}'
N['ExtFsdMax'] = f'{per_seed.event_f1.groupby("model").std().max():.2f}'
N['ExtPrecMin'] = f'{per_seed.event_precision.groupby("model").mean().min():.2f}'
N['NOldRec'], N['NOldSubj'] = str(e.recording.nunique()), str(e.subject.nunique())
N['OldMin'] = f'{e.drop_duplicates("recording").minutes.sum():.0f}'

# ---------------------------------------------------------------- calibration (C = 120 s)
cs = pd.read_csv(os.path.join(R, 'calibration', 'calibration_summary.csv'))
cp = pd.read_csv(os.path.join(R, 'calibration', 'calibration_paired.csv'))
c = cs[cs.calib_s == 120].set_index(['model', 'method'])
for m, k in M.items():
    for meth, tag in [('zero_shot', 'Zs'), ('calibrated', 'Fr'), ('calibrated_event', 'Ev'), ('oracle', 'Or')]:
        N[f'Cal{tag}{k}'] = f3(c.loc[(m, meth), 'event_f1_mean']); N[f'Cal{tag}sd{k}'] = f3(c.loc[(m, meth), 'event_f1_std'])
        N[f'Cal{tag}Fa{k}'] = f1(c.loc[(m, meth), 'fa_per_min_mean']); N[f'Cal{tag}Thr{k}'] = f'{c.loc[(m, meth), "threshold_mean"]:.2f}'
    r = cp[(cp.calib_s == 120) & (cp.model == m) & (cp.method == 'calibrated_event')].iloc[0]
    N[f'CalGain{k}'] = f'{r.d_event_f1_mean:+.3f}'; N[f'CalBetter{k}'] = str(int(r.n_better)); N['CalPairs'] = str(int(r.n))
zs = c.xs('zero_shot', level='method').event_f1_mean; ev = c.xs('calibrated_event', level='method').event_f1_mean
fr = c.xs('calibrated', level='method')
N['SpreadZs'], N['SpreadEv'] = f3(zs.max() - zs.min()), f3(ev.max() - ev.min())
N['CalEvMin'], N['CalEvMax'] = f3(ev.min()), f3(ev.max())
N['FrThrMin'], N['FrThrMax'] = f'{fr.threshold_mean.min():.2f}', f'{fr.threshold_mean.max():.2f}'
N['FrFaMin'], N['FrFaMax'] = f'{fr.fa_per_min_mean.min():.0f}', f'{fr.fa_per_min_mean.max():.0f}'
for C in (60, 300):
    q = cp[(cp.calib_s == C) & (cp.method == 'calibrated_event')]
    N[f'Gain{"Sixty" if C == 60 else "Threehundred"}Min'] = f'{q.d_event_f1_mean.min():+.3f}'

# ---------------------------------------------------------------- LOSO
lo = pd.read_csv(os.path.join(R, 'loso.csv'))
seeds = sorted(lo.seed.unique()); N['LosoSeeds'] = str(len(seeds))
z = e[e.seed.isin(seeds)]
for m, k in [('crnn', 'Crnn'), ('cnn14', 'Cnn')]:
    N[f'LosoZsF{k}'] = f3(z[z.model == m].event_f1.mean()); N[f'LosoZsAuc{k}'] = f3(z[z.model == m].frame_auroc.mean())
    for v, t in [('old_only', 'Old'), ('warsaw+old', 'Both')]:
        d = lo[(lo.model == m) & (lo.variant == v)]
        N[f'Loso{t}F{k}'] = f3(d.event_f1.mean()); N[f'Loso{t}Auc{k}'] = f3(d.frame_auroc.mean())
N['LosoThrMin'], N['LosoThrMax'] = f'{lo.threshold.min():.2f}', f'{lo.threshold.max():.2f}'

# ---------------------------------------------------------------- error analysis
d = pd.read_csv(os.path.join(R, 'recall_by_duration.csv'))
N['ShortRecMin'], N['ShortRecMax'] = f'{d[d.dur_bin == "<15"]["mean"].min():.2f}', f'{d[d.dur_bin == "<15"]["mean"].max():.2f}'

with open(os.path.join(A.out, 'numbers.tex'), 'w', encoding='utf-8') as fh:
    fh.write(f'% generated by make_numbers.py from {os.path.abspath(R)} {A.run}\n')
    for k2, v in N.items():
        assert k2.isalpha(), k2
        fh.write(f'\\newcommand{{\\{k2}}}{{{v}}}\n')
print(len(N), 'macros ->', os.path.join(A.out, 'numbers.tex'))

# ---------------------------------------------------------------- figure (one column)
import matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
plt.rcParams.update({'font.size': 7.5, 'axes.spines.top': False, 'axes.spines.right': False, 'pdf.fonttype': 42})
order = ['lgbm', 'crnn', 'cnn14', 'hubert']; lab = ['LightGBM', 'CRNN', 'CNN14', 'HuBERT']
meths = [('zero_shot', 'Zero-shot (Warsaw threshold)', '#9aa0a6'), ('calibrated', 'Calibrated, frame-F1 rule', '#f2b66d'),
         ('calibrated_event', 'Calibrated, event-F1 rule', '#2a78d6')]
fig, ax = plt.subplots(figsize=(3.45, 1.9)); w = 0.26
for j, (meth, name, col) in enumerate(meths):
    mu = [c.loc[(m, meth), 'event_f1_mean'] for m in order]; sd = [c.loc[(m, meth), 'event_f1_std'] for m in order]
    ax.bar(np.arange(4) + (j - 1) * w, mu, w * 0.92, yerr=sd, color=col, label=name, capsize=1.5, error_kw={'lw': 0.6})
ax.set_xticks(range(4)); ax.set_xticklabels(lab); ax.set_ylim(0, 0.9); ax.set_ylabel('Event F1 (Oldenburg)')
ax.legend(frameon=False, fontsize=6.3, loc='upper center', bbox_to_anchor=(0.5, 1.22), ncol=2)
fig.tight_layout(pad=0.3); fig.savefig(os.path.join(A.out, 'fig_calibration.pdf')); fig.savefig(os.path.join(A.out, 'fig_calibration.png'), dpi=300)
print('figure written')
