"""Build every number, table and figure of the BPEX manuscript from the phase 3 result CSVs.

Writes, next to this script: numbers.tex (macros, via ../make_numbers.py), tables.tex (full LaTeX tables)
and fig1_internal.pdf, fig2_calibration.pdf, fig3_per_recording.pdf.
Usage: python make_bpex.py <repo>/phase3/results --clips 1487 --subjects 18 --events 5335 --run "label"
"""
import argparse, os, re, subprocess, sys
import numpy as np, pandas as pd
import matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt

p = argparse.ArgumentParser()
p.add_argument('results'); p.add_argument('--clips', required=True); p.add_argument('--subjects', required=True)
p.add_argument('--events', required=True); p.add_argument('--run', default='')
A = p.parse_args()
HERE = os.path.dirname(os.path.abspath(__file__)); R = A.results
subprocess.run([sys.executable, os.path.join(HERE, '..', 'make_numbers.py'), R, '--clips', A.clips, '--subjects', A.subjects,
                '--events', A.events, '--run', A.run, '--out', HERE], check=True)
os.replace(os.path.join(HERE, 'fig_calibration.pdf'), os.path.join(HERE, 'fig2_calibration.pdf'))
os.remove(os.path.join(HERE, 'fig_calibration.png'))

ORD = ['lgbm', 'crnn', 'cnn14', 'hubert']; NM = {'lgbm': 'LightGBM', 'crnn': 'CRNN', 'cnn14': 'CNN14', 'hubert': 'HuBERT'}
COL = {'lgbm': '#e8a33d', 'crnn': '#2a78d6', 'cnn14': '#e0603a', 'hubert': '#1aa37a'}
f3 = lambda x: f'{x:.3f}'
ci = pd.read_csv(os.path.join(R, 'internal_pooled_ci.csv')); pc = pd.read_csv(os.path.join(R, 'paired_comparisons.csv'))
e = pd.read_csv(os.path.join(R, 'external.csv')); lo = pd.read_csv(os.path.join(R, 'loso.csv'))
cs = pd.read_csv(os.path.join(R, 'calibration', 'calibration_summary.csv')); cp = pd.read_csv(os.path.join(R, 'calibration', 'calibration_paired.csv'))
cr = pd.read_csv(os.path.join(R, 'calibration', 'calibration_per_recording.csv')); du = pd.read_csv(os.path.join(R, 'recall_by_duration.csv'))
T = []

def table(label, caption, colspec, header, rows):
    T.append('\\begin{table}[htbp]\n\\caption{' + caption + '}\\label{' + label + '}\n\\centering\\small\\sffamily\n\\begin{tabular}{' + colspec + '}\n\\toprule\n'
             + header + ' \\\\\n\\midrule\n' + ' \\\\\n'.join(rows) + ' \\\\\n\\bottomrule\n\\end{tabular}\n\\end{table}\n')

# Table: Oldenburg recordings
rec = e.drop_duplicates('recording').sort_values('recording')
table('tab:old', 'Oldenburg recording files used as the external test set (annotated events counted from the annotation files).',
      'llrr', 'File & Subject & Minutes & Events',
      [f"\\texttt{{{r.recording.replace('_', '\\_')}}} & \\texttt{{{r.subject}}} & {r.minutes:.1f} & {int(r.n_ann)}" for r in rec.itertuples()]
      + [f"Total & {rec.subject.nunique()} subjects & {rec.minutes.sum():.1f} & {int(rec.n_ann.sum())}"])

# Table: internal
rows = []
for m in ORD:
    g = ci[(ci.model == m) & (ci.protocol == 'grouped')]
    r = ci[(ci.model == m) & (ci.protocol == 'random')].iloc[0]; o = ci[(ci.model == m) & (ci.protocol == 'official')].iloc[0]
    inf = pc[pc.comparison.str.startswith(m + ':')].iloc[0]
    rows.append(f"{NM[m]} & {f3(g.event_f1.mean())} [{f3(g.event_f1_lo.mean())}, {f3(g.event_f1_hi.mean())}] & {f3(g.event_precision.mean())} & {f3(g.event_recall.mean())} & {f3(g.frame_auroc.mean())} & {f3(r.event_f1)} & {f3(o.event_f1)} & +{f3(inf.delta_f1)} [{f3(inf.lo)}, {f3(inf.hi)}]")
table('tab:internal', 'Internal results on the Warsaw data. Grouped: subject-grouped 5-fold cross-validation, mean of three seeds, with 95\\% subject-bootstrap interval. Random and official: seed 0. Inflation: random minus grouped event F1 for seed 0, paired bootstrap interval.',
      'lccccccc', 'Model & Event F1 (grouped) & Prec. & Rec. & AUROC & Random & Official & Inflation', rows)

# Table: paired comparisons with CRNN
rows = []
for m in ['cnn14', 'hubert', 'lgbm']:
    for r in pc[pc.comparison == f'{m} - crnn'].itertuples():
        rows.append(f"{NM[m]} $-$ CRNN & {r.seed.replace('s', '')} & {r.delta_f1:+.3f} & [{r.lo:+.3f}, {r.hi:+.3f}]")
table('tab:paired', 'Paired differences in grouped event F1 against CRNN, per seed, with 95\\% subject-bootstrap intervals.',
      'lccc', 'Comparison & Seed & $\\Delta$ event F1 & 95\\% interval', rows)

# Table: external zero-shot
ps = e.groupby(['model', 'seed'])[['event_f1', 'event_precision', 'event_recall', 'fa_per_min', 'frame_auroc', 'recall_SB', 'recall_MB', 'recall_CRS', 'recall_HS']].mean()
rows = []
for m in ORD:
    s = ps.loc[m]
    rows.append(f"{NM[m]} & {f3(s.event_f1.mean())} $\\pm$ {f3(s.event_f1.std())} & {f3(s.event_precision.mean())} & {f3(s.event_recall.mean())} & {s.fa_per_min.mean():.1f} & {f3(s.frame_auroc.mean())} & {s.recall_SB.mean():.2f} & {s.recall_MB.mean():.2f} & {s.recall_CRS.mean():.2f} & {s.recall_HS.mean():.2f}")
table('tab:external', 'Zero-shot results on Oldenburg (Warsaw threshold). Mean over the seven files, then mean ($\\pm$ s.d.) over three seeds. FA/min: unmatched predicted events per minute. Last four columns: recall by annotated sound type (SB single burst, MB multiple bursts, CRS continuous random sound, HS harmonic sound).',
      'lccccccccc', 'Model & Event F1 & Prec. & Rec. & FA/min & AUROC & SB & MB & CRS & HS', rows)

# Table: per subject zero-shot
sub = e.groupby(['model', 'subject']).event_f1.mean().unstack()
subs = list(sub.columns)
table('tab:subject', 'Zero-shot event F1 on Oldenburg by subject (mean over files and seeds).',
      'l' + 'c' * len(subs), 'Model & ' + ' & '.join(f'\\texttt{{{s}}}' for s in subs),
      [NM[m] + ' & ' + ' & '.join(f3(sub.loc[m, s]) for s in subs) for m in ORD])

# Table: calibration
rows = []
for C in (60, 120, 300):
    for m in ORD:
        z = cs[(cs.calib_s == C) & (cs.model == m)].set_index('method')
        q = cp[(cp.calib_s == C) & (cp.model == m) & (cp.method == 'calibrated_event')].iloc[0]
        rows.append(("\\midrule " if (m == ORD[0] and C != 60) else "") + f"{C if m == ORD[0] else ''} & {NM[m]} & {f3(z.loc['zero_shot', 'event_f1_mean'])} & {f3(z.loc['calibrated', 'event_f1_mean'])} & {f3(z.loc['calibrated_event', 'event_f1_mean'])} $\\pm$ {f3(z.loc['calibrated_event', 'event_f1_std'])} & {q.d_event_f1_mean:+.3f} & {int(q.n_better)}/{int(q.n)} & {z.loc['calibrated_event', 'fa_per_min_mean']:.1f}")
table('tab:cal', 'Threshold calibration on the first $C$ seconds of each Oldenburg file, scored on the rest. Zero-shot is scored on the same remaining audio. Gain and \\emph{better} compare the event-F1 rule with zero-shot over 21 file--seed pairs. FA/min refers to the event-F1 rule.',
      'clcccccc', '$C$ (s) & Model & Zero-shot & Frame-F1 rule & Event-F1 rule & Gain & Better & FA/min', rows)

# Table: LOSO
rows = []
for m in ['crnn', 'cnn14']:
    z = e[(e.model == m) & e.seed.isin(lo.seed.unique())]
    rows.append(f"{NM[m]} & zero-shot (Warsaw only) & {f3(z.event_f1.mean())} & {f3(z.frame_auroc.mean())}")
    for v, nm in [('old_only', 'three Oldenburg subjects'), ('warsaw+old', 'Warsaw + three Oldenburg subjects')]:
        d = lo[(lo.model == m) & (lo.variant == v)]
        rows.append(f" & {nm} & {f3(d.event_f1.mean())} & {f3(d.frame_auroc.mean())}")
table('tab:loso', 'Leave-one-subject-out fine-tuning on Oldenburg (mean over held-out files and three seeds), against zero-shot on the same seeds.',
      'llcc', 'Model & Training data & Event F1 & Frame AUROC', rows)

# Table: recall by duration
bins = ['<15', '15-25', '25-40', '40-80', '>80']
d = du.pivot(index='model', columns='dur_bin', values='mean')
n = du.groupby('dur_bin')['size'].first()
table('tab:dur', 'Warsaw event recall by annotated event duration (grouped protocol). Last row: event instances per bin, summed over the three seeds.',
      'lccccc', 'Model & ' + ' & '.join(b.replace('<', '$<$').replace('>', '$>$') + ' ms' for b in bins),
      [NM[m] + ' & ' + ' & '.join(f'{d.loc[m, b]:.2f}' for b in bins) for m in ORD] + ['Events & ' + ' & '.join(str(int(n[b])) for b in bins)])
FIT = r'\resizebox{\ifdim\width>\textwidth\textwidth\else\width\fi}{!}{'  # shrink only tables wider than the text
T = [t.replace(r'\begin{tabular}', FIT + r'\begin{tabular}').replace(r'\end{tabular}', r'\end{tabular}}') for t in T]
open(os.path.join(HERE, 'tables.tex'), 'w', encoding='utf-8').write(f'% generated by make_bpex.py {A.run}\n' + '\n'.join(T))
for t in T:  # one file per table, so main.tex can place each next to its text
    lab = re.search(r'\\label\{tab:([a-z]+)\}', t).group(1)
    open(os.path.join(HERE, f'tab_{lab}.tex'), 'w', encoding='utf-8').write(t)

# Fig 1: internal grouped vs random vs official
plt.rcParams.update({'font.size': 8, 'axes.spines.top': False, 'axes.spines.right': False, 'pdf.fonttype': 42})
fig, ax = plt.subplots(figsize=(5.2, 2.4)); w = 0.26
for j, (prot, name, c) in enumerate([('grouped', 'Subject-grouped', '#2a78d6'), ('random', 'Random clip split', '#9aa0a6'), ('official', 'Official split', '#c9ccd1')]):
    mu, lo_, hi_ = [], [], []
    for m in ORD:
        g = ci[(ci.model == m) & (ci.protocol == prot)]
        mu.append(g.event_f1.mean()); lo_.append(g.event_f1.mean() - g.event_f1_lo.mean()); hi_.append(g.event_f1_hi.mean() - g.event_f1.mean())
    ax.bar(np.arange(4) + (j - 1) * w, mu, w * 0.92, yerr=[lo_, hi_], color=c, label=name, capsize=1.5, error_kw={'lw': 0.6})
ax.set_xticks(range(4)); ax.set_xticklabels([NM[m] for m in ORD]); ax.set_ylim(0, 0.85); ax.set_ylabel('Event F1 (Warsaw)')
ax.legend(frameon=False, ncol=3, loc='upper center', bbox_to_anchor=(0.5, 1.15), fontsize=7)
fig.tight_layout(pad=0.3); fig.savefig(os.path.join(HERE, 'fig1_internal.pdf')); plt.close(fig)

# Fig 3: per file, zero-shot vs event-F1 calibration (C = 120 s), mean over seeds
c120 = cr[cr.calib_s == 120].groupby(['model', 'recording', 'method']).event_f1.mean().unstack()
fig, ax = plt.subplots(figsize=(3.3, 3.1))
ax.plot([0, 1], [0, 1], color='#bbb', lw=0.8, zorder=0)
for m in ORD:
    s = c120.loc[m]; ax.scatter(s.zero_shot, s.calibrated_event, s=18, color=COL[m], label=NM[m], edgecolor='white', lw=0.5)
ax.set_xlim(0, 1); ax.set_ylim(0, 1); ax.set_aspect('equal')
ax.set_xlabel('Event F1, zero-shot'); ax.set_ylabel('Event F1, event-F1 calibration (120 s)')
ax.legend(frameon=False, fontsize=7, loc='lower right')
fig.tight_layout(pad=0.3); fig.savefig(os.path.join(HERE, 'fig3_per_recording.pdf')); fig.savefig(os.path.join(HERE, 'fig3_per_recording.png'), dpi=200); plt.close(fig)
below = int((c120.calibrated_event < c120.zero_shot).sum())
with open(os.path.join(HERE, 'numbers.tex'), 'a', encoding='utf-8') as fh:
    fh.write(f'\\newcommand{{\\NFileBelow}}{{{below}}}\n\\newcommand{{\\NFilePoints}}{{{len(c120)}}}\n'
             f'\\newcommand{{\\NOldEvents}}{{{int(rec.n_ann.sum()):,}}}\n'.replace(',', '{,}'))
print('tables, figures written; files below diagonal:', below, 'of', len(c120))
