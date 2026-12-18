"""Per-device threshold calibration on Oldenburg (no retraining).

Uses the zero-shot Oldenburg probability traces that phase3.py saves (ext_<model>_grouped_s<seed>.npz: the mean of the
5 Warsaw-trained grouped-fold models, one value per 10 ms frame) and the transferred thresholds in external.csv.

For every recording, model and seed:
  calibrated : threshold chosen on the recording's first C seconds of labelled audio (same 37-value grid as phase 3,
               0.05-0.95, maximising frame F1), then applied to the rest of the recording
  zero-shot  : the Warsaw threshold (median of the 5 fold thresholds), applied to the same rest of the recording
  calibrated_event : as calibrated, but the threshold maximises event F1 (external metric) on the calibration
               window instead of frame F1 (secondary; frame F1 can favour low thresholds that fragment events)
  oracle     : threshold chosen on the evaluation part itself (upper bound, not a usable method)
Events are scored with phase 3's external metric code (precision = detection inside any annotated activity,
recall one-to-one). Annotated events that start inside the calibration window are excluded from evaluation.
C = 120 s is the primary setting; 60 s and 300 s are a sensitivity check.

Usage: python calibrate.py --pred <dir with ext_*.npz and external.csv> --old <dir with record_*.txt> --out <dir>
"""
import argparse, glob, math, os, re, subprocess
import numpy as np, pandas as pd
from sklearn.metrics import f1_score, roc_auc_score

p = argparse.ArgumentParser()
p.add_argument('--pred', required=True)
p.add_argument('--old', default='/kaggle/working/old')
p.add_argument('--out', default='/kaggle/working/calibration')
p.add_argument('--calib_s', default='120,60,300')
A = p.parse_args()
os.makedirs(A.out, exist_ok=True); os.makedirs(A.old, exist_ok=True)
HOP = 0.010
GRID = np.linspace(0.05, 0.95, 37)
TXT = {'record_300424001_1': '52988432', 'record_300424001_2': '52988435', 'record_080524001_1': '52988438',
       'record_080524002_2': '52988420', 'record_100524001_1': '52988423', 'record_100524001_2': '52988426',
       'record_150524003_1': '52988429'}

# ---------------------------------------------------------------- metric code copied from phase3.py (unchanged)
def frame_labels(iv, n):
    lab = np.zeros(n, np.float32); c = np.arange(n) * HOP
    for s, e in iv: lab[(c + HOP / 2 > s) & (c - HOP / 2 < e)] = 1
    return lab

def to_events(b, gap=2):
    d = np.diff(np.concatenate([[0], np.asarray(b).astype(np.int8), [0]]))
    on_i, off_i = np.where(d == 1)[0], np.where(d == -1)[0]
    merged = []
    for s, e in zip(on_i, off_i):
        if merged and s - merged[-1][1] <= gap: merged[-1][1] = e
        else: merged.append([s, e])
    return [(s * HOP, e * HOP) for s, e in merged]

def merge_iv(iv):
    iv = sorted(iv); out = []
    for s, e in iv:
        if out and s <= out[-1][1]: out[-1][1] = max(out[-1][1], e)
        else: out.append([s, e])
    return np.array(out) if out else np.zeros((0, 2))

def overlaps_any(q, U):
    if len(U) == 0 or len(q) == 0: return np.zeros(len(q), bool)
    i = np.searchsorted(U[:, 0], q[:, 1], side='left') - 1
    ok = i >= 0; i = np.clip(i, 0, len(U) - 1)
    return ok & (U[i, 1] > q[:, 0])

def one_to_one(gt, pe):
    hit = np.zeros(len(gt), bool)
    if len(pe) == 0: return hit
    used = np.zeros(len(pe), bool); o = np.argsort(gt[:, 0])
    for i in o:
        s, e = gt[i]; j = int(np.searchsorted(pe[:, 1], s, side='right'))
        while j < len(pe) and pe[j, 0] < e:
            if not used[j]: used[j] = True; hit[i] = True; break
            j += 1
    return hit

def segment_f1(prob_b, U, dur, seg=0.1):
    ns = int(math.ceil(dur / seg)); ref = np.zeros(ns, bool); est = np.zeros(ns, bool)
    for s, e in U: ref[int(s / seg):int(math.ceil(e / seg))] = True
    f = np.where(prob_b)[0]; est[np.minimum((f * HOP / seg).astype(int), ns - 1)] = True
    tp = (ref & est).sum(); fp = (~ref & est).sum(); fn = (ref & ~est).sum()
    return float(2 * tp / (2 * tp + fp + fn)) if tp + fp + fn else 0.0

def ext_metrics(prob, ann, dur, thr):
    b = prob > thr
    pe = np.array(to_events(b)) if b.any() else np.zeros((0, 2))
    U = merge_iv(ann[['s', 'e']].values.tolist())
    hit_p = overlaps_any(pe, U); hit_g = one_to_one(ann[['s', 'e']].values, pe)
    P = hit_p.mean() if len(pe) else 0.0; R = hit_g.mean() if len(ann) else 0.0
    mask = frame_labels(U, len(prob))
    r = dict(event_precision=float(P), event_recall=float(R), event_f1=float(2 * P * R / (P + R)) if P + R else 0.0,
             segment_f1=segment_f1(b, U, dur), duty_cycle=float(b.mean()),
             fa_per_min=float((~hit_p).sum() / (dur / 60)), n_pred=int(len(pe)), n_ann=int(len(ann)),
             frame_auroc=float(roc_auc_score(mask, prob)) if 0 < mask.mean() < 1 else np.nan, threshold=thr)
    for t in ['SB', 'MB', 'CRS', 'HS']:
        m = (ann.type == t).values
        r[f'recall_{t}'] = float(hit_g[m].mean()) if m.any() else np.nan
    return r

def tune_thr(prob, y):
    best = (0.5, -1)
    for t in GRID:
        f = f1_score(y.ravel(), (prob.ravel() > t).astype(int), zero_division=0)
        if f > best[1]: best = (t, f)
    return float(best[0])

def tune_thr_event(prob, ann, dur):
    best = (0.5, -1)
    for t in GRID:
        f = ext_metrics(prob, ann, dur, t)['event_f1'] if len(ann) else 0.0
        if f > best[1]: best = (t, f)
    return float(best[0])

# ---------------------------------------------------------------- data
ext_csv = glob.glob(os.path.join(A.pred, '**', 'external.csv'), recursive=True)
npzs = sorted(glob.glob(os.path.join(A.pred, '**', 'ext_*_grouped_s*.npz'), recursive=True))
assert ext_csv and npzs, 'need external.csv and ext_*_grouped_s*.npz under --pred'
EXT = pd.read_csv(ext_csv[0])
print('predictions:', [os.path.basename(f) for f in npzs])

def load_ann(n, dur):
    fp = os.path.join(A.old, n + '.txt')
    if not os.path.exists(fp) or os.path.getsize(fp) < 100:
        subprocess.run(['curl', '-sL', '--retry', '3', '-o', fp, f'https://ndownloader.figshare.com/files/{TXT[n]}'])
    a = pd.read_csv(fp, sep='\t', header=None, names=['s', 'e', 't'])
    a['t'] = a.t.astype(str).str.strip(); a = a[(a.e > a.s) & (a.s < dur)].reset_index(drop=True)
    a['type'] = a.t.where(a.t.isin(['SB', 'MB', 'CRS', 'HS']), 'other')
    return a

rows, check = [], []
for f in npzs:
    model, seed = re.match(r'ext_(\w+?)_grouped_s(\d+)\.npz', os.path.basename(f)).groups(); seed = int(seed)
    Z = np.load(f)
    for n in Z.files:
        prob = Z[n].astype(np.float32)
        e = EXT[(EXT.model == model) & (EXT.seed == seed) & (EXT.recording == n)].iloc[0]
        dur = len(prob) * HOP; ann = load_ann(n, dur); thr0 = float(e.threshold)
        # sanity: whole-recording zero-shot must reproduce external.csv
        full = ext_metrics(prob, ann, dur, thr0)
        check.append(dict(model=model, seed=seed, recording=n, f1_here=full['event_f1'], f1_csv=e.event_f1))
        y = frame_labels(merge_iv(ann[['s', 'e']].values.tolist()), len(prob))
        for C in [float(c) for c in A.calib_s.split(',')]:
            k = int(round(C / HOP))
            ev_ann = ann[ann.s >= C].copy(); ev_ann[['s', 'e']] -= C
            pr, de = prob[k:], dur - C
            thr_c = tune_thr(prob[:k], y[:k]); thr_o = tune_thr(pr, y[k:])
            thr_ce = tune_thr_event(prob[:k], ann[ann.s < C], C)
            for method, t in (('zero_shot', thr0), ('calibrated', thr_c), ('calibrated_event', thr_ce), ('oracle', thr_o)):
                r = ext_metrics(pr, ev_ann, de, t)
                r.update(model=model, seed=seed, recording=n, subject=e.subject, calib_s=C, method=method,
                         calib_pos_frac=float(y[:k].mean()), eval_minutes=de / 60)
                rows.append(r)
    print('done', model, seed, flush=True)

CK = pd.DataFrame(check); CK['diff'] = (CK.f1_here - CK.f1_csv).abs()
CK.to_csv(os.path.join(A.out, 'sanity_zero_shot_full.csv'), index=False)
print('sanity: max |event F1 here - external.csv| =', round(CK['diff'].max(), 4))

R = pd.DataFrame(rows); R.to_csv(os.path.join(A.out, 'calibration_per_recording.csv'), index=False)
M = ['event_f1', 'event_precision', 'event_recall', 'fa_per_min', 'segment_f1', 'duty_cycle', 'threshold']
per_seed = R.groupby(['calib_s', 'model', 'method', 'seed'])[M].mean().reset_index()   # mean over 7 recordings
S = per_seed.groupby(['calib_s', 'model', 'method'])[M].agg(['mean', 'std']).round(4)
S.columns = [f'{a}_{b}' for a, b in S.columns]; S = S.reset_index()
S.to_csv(os.path.join(A.out, 'calibration_summary.csv'), index=False)
# paired difference calibrated - zero-shot, per recording and seed
W = R.pivot_table(index=['calib_s', 'model', 'seed', 'recording'], columns='method', values=['event_f1', 'fa_per_min', 'event_recall'])
D = pd.concat([pd.DataFrame({f'd_{m}': W[(m, c)] - W[(m, 'zero_shot')] for m in ['event_f1', 'event_recall', 'fa_per_min']}).assign(method=c)
               for c in ('calibrated', 'calibrated_event')]).reset_index()
DS = D.groupby(['calib_s', 'model', 'method']).agg(d_event_f1_mean=('d_event_f1', 'mean'), n_better=('d_event_f1', lambda x: int((x > 0).sum())),
                                        n=('d_event_f1', 'size'), d_recall_mean=('d_event_recall', 'mean'),
                                        d_fa_per_min_mean=('d_fa_per_min', 'mean')).round(4).reset_index()
DS.to_csv(os.path.join(A.out, 'calibration_paired.csv'), index=False)
pd.set_option('display.width', 250); pd.set_option('display.max_columns', 30)
print(S[S.calib_s == 120][['model', 'method', 'event_f1_mean', 'event_f1_std', 'event_recall_mean', 'fa_per_min_mean', 'threshold_mean']].to_string(index=False))
print(DS.to_string(index=False))
