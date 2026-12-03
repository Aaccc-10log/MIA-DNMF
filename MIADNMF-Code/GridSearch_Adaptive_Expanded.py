"""Budgeted adaptive CADDNMF search: best single-run PUR per dataset.
Place beside Main_test.py. Uses previous fixed-model best_params.json as anchors.
"""
import csv
import hashlib
import itertools
import json
import math
import os
import re
import subprocess
import sys
import time
from pathlib import Path
from statistics import mean, pstdev

ROOT = Path(__file__).resolve().parent
SAVE = ROOT / 'Log' / 'GridSearch_Adaptive_Expanded'
PRIOR_FILES = [ROOT / 'Log' / 'GridSearch_FullModel' / 'best_params.json',
               ROOT / 'Log' / 'GridSearch_PUR' / 'best_params.json',
               ROOT / 'best_params.json']
DATASETS = None
FIXED = dict(epochs=400, pre_iterations=100, warmup_epochs=50,
             learning_rate=0.005, weight_decay=0.0, times=3,
             seed=42, device='cuda', print_interval=100,
             diffusion_type='adaptive')
JOINT = False
# Stage 1: one-factor variations around each dataset's previous winner.
# alpha is initialization only. Retain the previous alpha and sample nearby alternatives.
DEFAULT_ANCHOR = dict(alpha=0.3, rho=0.5, diffusion_steps=4,
                      lambda_diff=0.01, lambda_mod=0.1, lambda_reg=0.01)
ALTERNATIVES = dict(alpha=[0.1, 0.3, 0.5, 0.7, 0.9], rho=[0.1, 0.5, 0.9, 0.95],
                    diffusion_steps=[2, 4, 6],
                    lambda_diff=[0.001, 0.005, 0.01, 0.1],
                    lambda_mod=[0.001, 0.01, 0.1, 1.0],
                    lambda_reg=[0.001, 0.005, 0.01, 0.1])
MAX_ALTERNATIVES_PER_PARAM = 3
# Stage 2: a small number of joint candidates using stage-1 results.
JOINT_BUDGET = 18
# Stage 3: optional longer training of the top configurations.
LONG_EPOCHS = 800
LONG_TOP_K = 4  # set 0 to skip
METRICS = ['ACC', 'NMI', 'ARI', 'AMI', 'PUR', 'F_score', 'Pair_F1']


def load_prior():
    for path in PRIOR_FILES:
        if path.is_file():
            print('Previous parameters:', path, flush=True)
            return json.loads(path.read_text(encoding='utf-8'))
    print('No previous best_params.json found; using default anchors.', flush=True)
    return {}


def anchor_for(dataset, prior):
    lookup = {k.lower(): v for k, v in prior.items()}
    old = lookup.get(dataset.lower(), {}).get('overall', {}).get('params', {})
    anchor = {**DEFAULT_ANCHOR, **{k: old[k] for k in DEFAULT_ANCHOR if k in old}}
    anchor['diffusion_steps'] = 4
    for key in ('lambda_diff', 'lambda_mod', 'lambda_reg'):
        if anchor[key] <= 0:
            anchor[key] = DEFAULT_ANCHOR[key]
    if not (0 < anchor['alpha'] < 1 and 0 < anchor['rho'] < 1):
        raise ValueError(f'{dataset}: anchor alpha/rho must be strictly between 0 and 1')
    return dict(mode='community', **anchor)


def stage_one(anchor):
    yield dict(anchor)
    for key, values in ALTERNATIVES.items():
        # For losses, favor adjacent orders of magnitude instead of distant values.
        distance = (lambda x: abs(math.log10(x / anchor[key]))) if key.startswith('lambda_') else (lambda x: abs(x-anchor[key]))
        values = sorted(set(values)-{anchor[key]}, key=lambda x: (distance(x), x))
        for value in values[:MAX_ALTERNATIVES_PER_PARAM]:
            yield dict(anchor, **{key: value})


def record_rank(rec):
    values = [float(r['PUR']) for r in rec['runs']]
    return max(values), mean(values), -pstdev(values)


def stage_two(anchor, records):
    """Try combinations of promising distinct one-factor changes, not a full product."""
    changes = {}
    for rec in sorted(records, key=record_rank, reverse=True):
        delta = [(k,v) for k,v in rec['params'].items() if anchor.get(k) != v]
        if len(delta) == 1:
            key, val = delta[0]
            changes.setdefault(key, val)
    seen = {json.dumps(r['params'], sort_keys=True) for r in records}
    count = 0
    if JOINT_BUDGET <= 0:
        return
    # Cover all 15 pairs of the six parameter families before adding triples.
    items = list(changes.items())
    groups = list(itertools.combinations(items, 2))
    groups += list(itertools.combinations(items, 3))
    for group in groups:
        candidate = dict(anchor, **dict(group))
        key = json.dumps(candidate, sort_keys=True)
        if key in seen:
            continue
        seen.add(key)
        yield candidate
        count += 1
        if count >= JOINT_BUDGET:
            return

def atomic_json(path, obj):
    tmp = path.with_suffix('.tmp')
    tmp.write_text(json.dumps(obj, indent=2, ensure_ascii=False,
                              allow_nan=False), encoding='utf-8')
    os.replace(tmp, path)


def write_csv(path, rows):
    if not rows:
        return
    fields = list(dict.fromkeys(k for row in rows for k in row))
    tmp = path.with_suffix('.tmp')
    with tmp.open('w', newline='', encoding='utf-8-sig') as f:
        writer = csv.DictWriter(f, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)
    os.replace(tmp, path)


def experiment_id(dataset, params, epochs):
    payload = dict(dataset=dataset, **params, **dict(FIXED, epochs=epochs), joint=JOINT)
    return hashlib.sha256(json.dumps(payload, sort_keys=True).encode()).hexdigest()[:20]


def run_experiment(dataset, params, eid, epochs):
    fixed = dict(FIXED, epochs=epochs)
    cmd = [sys.executable, '-u', str(ROOT / 'Main_test.py'), '--data', dataset]
    for key, value in {**params, **fixed}.items():
        cmd += ['--' + key, str(value)]
    if JOINT:
        cmd.append('--joint')
    log_path = SAVE / 'logs' / f'{dataset}_{eid}.txt'
    start = time.monotonic()
    with log_path.open('w', encoding='utf-8') as f:
        f.write('Command: ' + repr(cmd) + '\n')
        f.flush()
        with subprocess.Popen(cmd, cwd=ROOT, stdout=subprocess.PIPE,
                              stderr=subprocess.STDOUT, text=True,
                              encoding='utf-8', errors='replace') as proc:
            output = []
            try:
                for line in proc.stdout:
                    print(line, end='', flush=True)
                    f.write(line)
                    f.flush()
                    output.append(line)
                code = proc.wait()
            except BaseException:
                proc.terminate()
                try:
                    proc.wait(timeout=5)
                except subprocess.TimeoutExpired:
                    proc.kill()
                    proc.wait()
                raise
    if code != 0:
        raise RuntimeError(f'Training exit code {code}; see {log_path}')
    paths = re.findall(r'^Saved:\s*(.+)$', ''.join(output), re.MULTILINE)
    if not paths:
        raise RuntimeError('No Saved: path in output')
    out = Path(paths[-1].strip())
    if not out.is_absolute():
        out = ROOT / out
    actual = json.loads((out / 'config.json').read_text(encoding='utf-8'))
    for key, value in {**params, **fixed}.items():
        if actual.get(key) != value:
            raise ValueError(f'Actual config mismatch: {key}: {actual.get(key)} != {value}')
    data = json.loads((out / 'results.json').read_text(encoding='utf-8'))
    runs = data['runs']
    if len(runs) != fixed['times']:
        raise ValueError('Unexpected number of runs')
    for run in runs:
        if any(not math.isfinite(float(run[m])) for m in METRICS):
            raise ValueError('Non-finite metric')
    return dict(experiment_id=eid, dataset=dataset, params=params,
                training_config=actual, joint=JOINT, runs=runs,
                runtime=round(time.monotonic()-start, 3),
                result_path=str(out), log_path=str(log_path))


def summarize(records):
    all_rows, config_rows = [], []
    for rec in records:
        cfg = rec['training_config']
        base = dict(dataset=rec['dataset'], experiment_id=rec['experiment_id'],
                    **rec['params'], joint=rec['joint'])
        for key in FIXED:
            base[key] = cfg.get(key, FIXED[key])
        base['stage'] = rec.get('stage', '')
        base['diffusion_weights_path'] = str(Path(rec['result_path']) / 'diffusion_weights.json')
        base['layers'] = json.dumps(cfg['layers'])
        base['runtime'] = rec['runtime']
        base['result_path'] = rec['result_path']
        base['log_path'] = rec['log_path']
        rows = []
        for i, scores in enumerate(rec['runs']):
            rows.append(dict(**base, run=i+1, run_seed=int(cfg['seed'])+i,
                             **{m: float(scores[m]) for m in METRICS}))
        stats = {}
        for m in METRICS:
            values = [row[m] for row in rows]
            stats[m+'_mean'] = mean(values)
            stats[m+'_std'] = pstdev(values)
        for row in rows:
            row.update(stats)
        all_rows.extend(rows)
        config_rows.append(dict(max(rows, key=rank_key)))
    if not all_rows:
        return
    best_rows = []
    best_json = {}
    rec_map = {r['experiment_id']: r for r in records}
    for dataset in sorted({r['dataset'] for r in all_rows}):
        rows = [r for r in all_rows if r['dataset'] == dataset]
        selected = {'overall': max(rows, key=rank_key)}
        for mode in ('none', 'vanilla', 'community'):
            subset = [r for r in rows if r['mode'] == mode]
            if subset:
                selected[mode] = max(subset, key=rank_key)
        best_json[dataset] = {}
        for category, row in selected.items():
            best_rows.append(dict(category=category, **row))
            rec = rec_map[row['experiment_id']]
            best_json[dataset][category] = dict(
                params=rec['params'], training_config=rec['training_config'],
                run=row['run'], seed=row['run_seed'],
                metrics={m: row[m] for m in METRICS},
                summary={m: {'mean': row[m+'_mean'], 'std': row[m+'_std']} for m in METRICS},
                result_path=row['result_path'], experiment_id=row['experiment_id'],
                diffusion_weights_path=row['diffusion_weights_path'], stage=row['stage'])
    write_csv(SAVE/'all_runs.csv', all_rows)
    write_csv(SAVE/'all_results.csv', config_rows)
    write_csv(SAVE/'best_results.csv', best_rows)
    write_csv(SAVE/'best_per_dataset.csv', [r for r in best_rows if r['category']=='overall'])
    atomic_json(SAVE/'best_params.json', best_json)


def rank_key(row):
    # Select by single-run PUR; ties use group mean PUR, smaller std, then smaller seed.
    return (row['PUR'], row['PUR_mean'], -row['PUR_std'], -row['run_seed'])


def main():
    print('Starting efficient adaptive full-model search...', flush=True)
    if not (ROOT / 'Main_test.py').is_file():
        raise FileNotFoundError('Place script beside Main_test.py')
    (SAVE/'logs').mkdir(parents=True, exist_ok=True)
    datasets = DATASETS if DATASETS is not None else sorted(
        p.name for p in (ROOT/'Database').iterdir() if p.is_dir())
    datasets = [d for d in datasets if all((ROOT/'Database'/d/f).is_file()
                                          for f in ('edge.txt', 'group.txt'))]
    if not datasets:
        raise RuntimeError('No valid datasets')
    prior = load_prior()
    anchors = {d: anchor_for(d, prior) for d in datasets}
    # Isolate caches if the model source or search policy changes.
    model_files = [ROOT/'Main_test.py', *sorted((ROOT/'TestModel').glob('*.py'))]
    signature = dict(anchors=anchors, fixed=FIXED, alternatives=ALTERNATIVES,
                     max_alternatives=MAX_ALTERNATIVES_PER_PARAM,
                     joint=JOINT, budget=JOINT_BUDGET, long_epochs=LONG_EPOCHS,
                     long_top_k=LONG_TOP_K, policy_version=2,
                     model={str(p.relative_to(ROOT)): hashlib.sha256(p.read_bytes()).hexdigest() for p in model_files})
    plan_id = hashlib.sha256(json.dumps(signature, sort_keys=True).encode()).hexdigest()[:16]
    cache = SAVE/'experiments'/plan_id
    cache.mkdir(parents=True, exist_ok=True)
    atomic_json(SAVE/'search_plan.json', dict(plan_id=plan_id, **signature))
    records = {r['experiment_id']: r for p in cache.glob('*.json')
               for r in [json.loads(p.read_text(encoding='utf-8'))]}
    failures = []
    failure_path = SAVE/'failed_results.csv'
    if failure_path.exists():
        with failure_path.open(encoding='utf-8-sig', newline='') as f:
            failures = list(csv.DictReader(f))
    upper = sum(len(list(stage_one(a))) + JOINT_BUDGET + LONG_TOP_K for a in anchors.values())
    print(f'Datasets: {datasets}; at most {upper} configurations, {upper*FIXED["times"]} runs; cached: {len(records)}', flush=True)
    summarize(list(records.values()))

    def execute(dataset, params, epochs, stage):
        eid = experiment_id(dataset, params, epochs)
        if eid in records:
            print(f'[Cached] {dataset} {stage} {eid}', flush=True)
            return records[eid]
        print(f'[{dataset} | {stage} | epochs={epochs}] {params}', flush=True)
        try:
            rec = run_experiment(dataset, params, eid, epochs)
            rec['stage'] = stage
            atomic_json(cache/f'{eid}.json', rec)
        except Exception as e:
            failures.append(dict(plan_id=plan_id, dataset=dataset, experiment_id=eid,
                                 stage=stage, epochs=epochs, **params, error=str(e)))
            write_csv(failure_path, failures)
            print(f'Failed: {e}', flush=True)
            return None
        records[eid] = rec
        summarize(list(records.values()))
        return rec

    try:
        for dataset, anchor in anchors.items():
            print(f'\n=== {dataset}: anchor={anchor} ===', flush=True)
            first = [r for p in stage_one(anchor)
                     if (r := execute(dataset, p, FIXED['epochs'], 'local')) is not None]
            second = [r for p in stage_two(anchor, first)
                      if (r := execute(dataset, p, FIXED['epochs'], 'joint')) is not None]
            ranked = sorted(first + second, key=record_rank, reverse=True)
            if LONG_EPOCHS > FIXED['epochs']:
                for rec in ranked[:LONG_TOP_K]:
                    execute(dataset, rec['params'], LONG_EPOCHS, 'long')
    except KeyboardInterrupt:
        print('Interrupted; completed configurations cached. Run again to resume.', flush=True)
    finally:
        summarize(list(records.values()))
        print(f'Completed {len(records)} configurations. Results: {SAVE}', flush=True)


if __name__ == '__main__':
    main()
