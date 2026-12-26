"""Uncertainty of the real-data benchmark when the dependence between queries is taken into account.

real_bench.py reports per-query standard errors, which treat the scored queries as independent. They are not independent:
the queries of one target x item are read from the same trade series over overlapping windows. This script scores the same
rows with the same learners and seeds as real_bench.py and adds, for every comparison,

  per_query_se         the standard error as in real-benchmark.json (queries taken as independent)
  by_target_item       a cluster-robust standard error and a cluster bootstrap interval; whole target x item groups are
                       resampled, so the dependence inside a group is kept
  by_item              the same with the item as the cluster (fewer, larger clusters: a more conservative check)
  random_mean_of_draws the random reference as the mean of RANDOM_DRAWS random orders, next to the single draw of the record

It does not write or change real-benchmark.json. It writes real-benchmark-uncertainty.json and real-benchmark-uncertainty.txt
next to it, after checking that its point estimates equal the recorded ones.

Needs the observed declarations (data/integration.sqlite, data/observed-*.json) and the dataset cache of the benchmark.
Run in ml/ with the benchmark environment:   python -m benchmark.real_bench_uncertainty
"""
import json
import sys

import numpy as np

import benchmark.real_bench as rb
from benchmark.lab import OUT, CACHE, load_dataset, write, now
from benchmark.metrics import per_query_indices, _ndcg

BOOT = 10000
RANDOM_DRAWS = 200
SEED = 20261226
TOLERANCE = 5e-4  # largest difference from the recorded point estimates that still counts as a reproduction
METRICS = ('pairs_ordered_correctly', 'ndcg_at_3', 'ndcg_at_5_pos')
COUNT_KEY = {'pairs_ordered_correctly': 'pair_queries', 'ndcg_at_3': 'ndcg_at_3_queries', 'ndcg_at_5_pos': 'ndcg_at_5_pos_queries'}
COMPARISONS = (('persistence', 'random'), ('panel_model', 'random'), ('real_model', 'random'), ('real_plus_panel', 'random'),
               ('real_model', 'panel_model'), ('real_plus_panel', 'real_model'))
NEEDED = ('data/integration.sqlite', 'data/observed-exports.json', 'data/observed-imports.json', 'data/observed-wider.json')


def per_query_values(y, score, groups):
    """Per-query values of the three scores and the query key of each value. Same rules as real_bench.query_scores."""
    values = {m: [] for m in METRICS}
    keys = {m: [] for m in METRICS}
    for idx in per_query_indices(groups):
        yy, ss = y[idx], score[idx]
        positives = yy.sum()
        if positives == 0:
            continue
        key = str(groups[idx[0]])
        if len(idx) >= 5:
            values['ndcg_at_5_pos'].append(_ndcg(yy, ss, 5)); keys['ndcg_at_5_pos'].append(key)
        if positives < len(yy):
            order = ss[yy > 0][:, None] - ss[yy == 0][None, :]
            values['pairs_ordered_correctly'].append(float(np.mean((order > 0) + 0.5 * (order == 0)))); keys['pairs_ordered_correctly'].append(key)
            if len(idx) >= 4:
                values['ndcg_at_3'].append(_ndcg(yy, ss, 3)); keys['ndcg_at_3'].append(key)
    return {m: np.array(values[m], float) for m in METRICS}, {m: np.array(keys[m]) for m in METRICS}


def cluster_stats(d, labels, rng):
    """Mean of d with a cluster-robust standard error and a cluster bootstrap interval (clusters resampled whole)."""
    names, inverse = np.unique(labels, return_inverse=True)
    g, n, mean = len(names), len(d), float(d.mean())
    sums = np.bincount(inverse, weights=d, minlength=g)
    counts = np.bincount(inverse, minlength=g).astype(float)
    residual = sums - counts * mean
    draw = rng.integers(0, g, size=(BOOT, g))
    boot = sums[draw].sum(axis=1) / counts[draw].sum(axis=1)
    low, high = np.percentile(boot, [2.5, 97.5])
    return {'clusters': int(g), 'largest_cluster_share_of_queries': float(counts.max() / n),
            'cluster_robust_se': float(np.sqrt(g / (g - 1) * np.sum(residual ** 2)) / n) if g > 1 else None,
            'bootstrap_se': float(boot.std()), 'bootstrap_ci95': [float(low), float(high)],
            'bootstrap_share_at_or_below_zero': float(np.mean(boot <= 0)), 'bootstrap_share_at_or_above_zero': float(np.mean(boot >= 0))}


def describe(d, keys, rng):
    target_item = np.array([':'.join(k.split(':')[:2]) for k in keys])
    item = np.array([k.split(':')[1] for k in keys])
    return {'queries': int(len(d)), 'mean': float(d.mean()), 'per_query_se': float(d.std() / np.sqrt(len(d))),
            'by_target_item': cluster_stats(d, target_item, rng), 'by_item': cluster_stats(d, item, rng)}


def analyse(y, groups, systems):
    """systems: {name: score over the scored rows}; 'random' is the single draw of the record."""
    rng = np.random.default_rng(SEED)
    values, keys = {}, None
    for name, score in systems.items():
        values[name], k = per_query_values(y, score, groups)
        keys = keys or k
    draws = np.random.default_rng(SEED + 1)
    total = {m: np.zeros(len(keys[m])) for m in METRICS}
    for _ in range(RANDOM_DRAWS):
        v, _k = per_query_values(y, draws.random(len(y)), groups)
        for m in METRICS:
            total[m] += v[m]
    values['random_mean_of_draws'] = {m: total[m] / RANDOM_DRAWS for m in METRICS}
    scored = [m for m in METRICS if len(keys[m])]
    out = {'levels': {name: {m: describe(values[name][m], keys[m], rng) for m in scored} for name in values}, 'comparisons': []}
    for system, against in COMPARISONS:
        for reference in [against] + (['random_mean_of_draws'] if against == 'random' else []):
            for m in scored:
                out['comparisons'].append({'system': system, 'against': reference, 'metric': m,
                                           **describe(values[system][m] - values[reference][m], keys[m], rng)})
    return out


def prepare(pool, panel_model):
    """Scores of the five systems on the scored rows: the same steps, learners and seeds as real_bench.run."""
    import xgboost as xgb
    outbound, inbound, _reporters = rb.load_series(pool == 'wider')
    d = rb.build_rows(outbound, inbound)
    y, G, B, H, X = d['y'], d['G'], d['B'], d['H'], d['X']
    col = {n: i for i, n in enumerate(rb.PANEL_COLUMNS)}
    panel_margin = panel_model.predict(X, output_margin=True)
    real = np.full(len(y), np.nan); stacked = np.full(len(y), np.nan); Xs = np.column_stack([X, panel_margin])
    for year in range(int(rb.FIRST_SCORED[:4]), 1990 + int(B.max()) // 12 + 1):
        cut = rb.mi(f'{year}-01'); train = (B + H + 2) < cut; test = (B >= cut) & (B < cut + 12)
        if train.sum() < 300 or not test.any():
            continue
        for target, matrix in ((real, X), (stacked, Xs)):
            target[test] = np.mean([xgb.XGBClassifier(**rb.LEARNER, random_state=s).fit(matrix[train], y[train]).predict(matrix[test], output_margin=True) for s in range(5)], axis=0)
    scored = (B >= rb.mi(rb.FIRST_SCORED)) & np.isfinite(real)
    rng = np.random.default_rng(0)
    systems = {'random': rng.random(len(y)), 'persistence': np.minimum(X[:, col['ts_mom3_in']], X[:, col['ts_mom3_out']]),
               'panel_model': panel_margin, 'real_model': real, 'real_plus_panel': stacked}
    return y[scored], G[scored], {name: score[scored] for name, score in systems.items()}


def check(pool, levels):
    """Difference between these point estimates and the ones recorded in real-benchmark.json."""
    path = OUT / 'real-benchmark.json'
    record = json.loads(path.read_text(encoding='utf-8-sig'))['pools'].get(pool) if path.exists() else None
    if record is None:
        return {'record_found': False}
    worst, counts_equal, rows = 0.0, True, []
    for name, recorded in record['systems'].items():
        for m in METRICS:
            if m not in levels.get(name, {}) or recorded.get(m) is None:
                continue
            new = levels[name][m]
            worst = max(worst, abs(new['mean'] - recorded[m])); counts_equal &= new['queries'] == recorded[COUNT_KEY[m]]
            rows.append({'system': name, 'metric': m, 'recorded': recorded[m], 'recomputed': new['mean'],
                         'recorded_queries': recorded[COUNT_KEY[m]], 'recomputed_queries': new['queries']})
    return {'record_found': True, 'largest_absolute_difference': worst, 'query_counts_equal': bool(counts_equal),
            'reproduces_record': bool(worst <= TOLERANCE and counts_equal), 'tolerance': TOLERANCE, 'values': rows}


def summary(out):
    lines = ['Real-data benchmark: uncertainty with dependent queries', f"generated {out['generated_at_utc']}",
             f"bootstrap resamples {BOOT}, random draws {RANDOM_DRAWS}, seed {SEED}", '']
    for pool, result in out['pools'].items():
        r = result['reproduction']
        state = 'no record to compare with' if not r['record_found'] else (
            ('OK' if r['reproduces_record'] else 'NOT REPRODUCED - check data and environment before using these numbers')
            + f" (largest difference {r['largest_absolute_difference']:.6f}, query counts equal: {r['query_counts_equal']})")
        first = result['comparisons'][0]
        lines += [f'POOL {pool}', f'  reproduction of real-benchmark.json: {state}',
                  f"  clusters for {first['metric']}: target x item {first['by_target_item']['clusters']} "
                  f"(largest holds {first['by_target_item']['largest_cluster_share_of_queries']:.1%} of the queries), item {first['by_item']['clusters']}", '',
                  '  LEVELS (mean, 95% interval from the target x item bootstrap)']
        for name, level in result['levels'].items():
            for m, v in level.items():
                low, high = v['by_target_item']['bootstrap_ci95']
                lines.append(f"    {name:22s} {m:24s} {v['mean']:.4f}  [{low:.4f}, {high:.4f}]  n={v['queries']}")
        lines += ['', '  DIFFERENCES (system minus reference)',
                  f"    {'system':16s} {'reference':21s} {'metric':24s} {'diff':>8s} {'se_query':>9s} {'se_clust':>9s} {'ci95 target x item':>22s} {'ci95 item':>22s}"]
        for c in result['comparisons']:
            a, b = c['by_target_item'], c['by_item']
            lines.append(f"    {c['system']:16s} {c['against']:21s} {c['metric']:24s} {c['mean']:+8.4f} {c['per_query_se']:9.4f} {a['cluster_robust_se']:9.4f} "
                         f"{'[%+.4f, %+.4f]' % tuple(a['bootstrap_ci95']):>22s} {'[%+.4f, %+.4f]' % tuple(b['bootstrap_ci95']):>22s}")
        lines.append('')
    lines += ['se_query: queries taken as independent (as in real-benchmark.json). se_clust: cluster-robust, target x item.',
              'An interval that excludes zero means the difference holds when whole target x item groups (or items) are resampled.',
              'Clusters do not remove dependence between items or targets in the same calendar months.']
    return '\n'.join(lines) + '\n'


def main():
    missing = [p for p in NEEDED if not (rb.ROOT / p).exists()]
    if not (CACHE / 'dataset.npz').exists():
        missing.append(str((CACHE / 'dataset.npz').relative_to(rb.ROOT)))
    if missing:
        sys.exit('Missing files. Run this in the working copy that holds the observed data and the dataset cache:\n  ' + '\n  '.join(missing))
    import xgboost as xgb
    panel = load_dataset(); rows = panel['masks']['train'] & panel['grid'] & (panel['H'] <= 12)
    Xp = panel['X'][:, [panel['features'].index(n) for n in rb.PANEL_COLUMNS]]
    panel_model = xgb.XGBClassifier(**{**rb.LEARNER, 'max_depth': 5, 'n_estimators': 400}, random_state=42).fit(Xp[rows], panel['Y'][rows, 0].astype(int))
    out = {'generated_at_utc': now(), 'source': 'same rows, learners and seeds as benchmark.real_bench; real-benchmark.json is not changed',
           'clusters': 'target x item (primary) and item (check); whole clusters resampled', 'bootstrap_resamples': BOOT,
           'random_draws': RANDOM_DRAWS, 'seed': SEED, 'pools': {}}
    for pool in ('app', 'wider'):
        print(f'scoring pool {pool} ...', flush=True)
        y, groups, systems = prepare(pool, panel_model)
        result = analyse(y, groups, systems)
        result['reproduction'] = check(pool, result['levels'])
        out['pools'][pool] = result
    write('real-benchmark-uncertainty.json', out)
    text = summary(out)
    (OUT / 'real-benchmark-uncertainty.txt').write_text(text, encoding='utf-8')
    print(text)
    print('written:', OUT / 'real-benchmark-uncertainty.json', 'and .txt')


if __name__ == '__main__':
    main()
