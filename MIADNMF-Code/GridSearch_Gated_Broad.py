"""Budgeted adaptive CADDNMF search: best single-run PUR per dataset.
Place beside Main_test.py. Searches all parameters anew without historical anchors.
"""
import csv
import fcntl
import signal
import hashlib
import json
import math
import os
import re
import random
import subprocess
import sys
import time
from pathlib import Path
from statistics import mean, pstdev

ROOT = Path(__file__).resolve().parent
SAVE = ROOT / 'Log' / 'GridSearch_Gated_Broad'
DATASETS = None
FIXED = dict(epochs=400, pre_iterations=100, warmup_epochs=50,
             learning_rate=0.005, weight_decay=0.0, times=3,
             seed=42, device='cuda', print_interval=100,
             diffusion_type='gated', stats_hidden=16)
JOINT = False
SPACE = dict(alpha=[.1,.3,.5,.7,.9], rho=[.1,.5,.9,.95],
             diffusion_steps=[2,4,6], lambda_diff=[0.,.001,.01,.1],
             lambda_mod=[.001,.01,.1,1.], lambda_reg=[.001,.005,.01,.1],
             lambda_proto=[.001,.01,.05,.1,.5,1.],
             proto_temperature=[.1,.2,.5], stats_strength=[.5,1.,2.,4.], gate_init=[.2,.5,.8])
BROAD_PER_VARIANT = 80
REFINE_PER_VARIANT = 24
REFINE_TOP_K = 4
LONG_TOP_K = 6  # per loss variant
LONG_EPOCHS = 800
SEARCH_SEED = 2026
METRICS = ['ACC', 'NMI', 'ARI', 'AMI', 'PUR', 'F_score', 'Pair_F1']


def stage_one():
    # Balanced marginal coverage of every parameter; independent shuffling
    # creates multi-parameter combinations without a Cartesian explosion.
    rng = random.Random(SEARCH_SEED)
    for enabled in (False, True):
        space = dict(SPACE, lambda_diff=[v for v in SPACE['lambda_diff'] if (v > 0) == enabled])
        seen = set()
        n = BROAD_PER_VARIANT
        if n > math.prod(len(v) for v in space.values()):
            raise ValueError('Broad budget exceeds available configurations')
        while len(seen) < n:
            columns = []
            for values in space.values():
                col = (list(values) * ((n+len(values)-1)//len(values)))[:n]
                rng.shuffle(col)
                columns.append(col)
            for vals in zip(*columns):
                if vals in seen:
                    continue
                seen.add(vals)
                yield dict(mode='community', **dict(zip(space, vals)))
                if len(seen) == n:
                    break


def record_rank(rec):
    values = [float(r['PUR']) for r in rec['runs']]
    return max(values), mean(values), -pstdev(values)


def stage_two(records):
    rng = random.Random(SEARCH_SEED+1)
    seen = {json.dumps(r['params'], sort_keys=True) for r in records}
    for enabled in (False, True):
        ranked = sorted([r for r in records if (r['params']['lambda_diff']>0)==enabled],
                        key=record_rank, reverse=True)[:REFINE_TOP_K]
        if not ranked:
            continue
        count = 0
        for attempt in range(REFINE_PER_VARIANT*100):
            p = dict(ranked[attempt % len(ranked)]['params'])
            space = dict(SPACE, lambda_diff=[v for v in SPACE['lambda_diff'] if (v>0)==enabled])
            keys = [k for k,v in space.items() if len(v)>1]
            # Both single-parameter and true joint perturbations.
            for k in rng.sample(keys, 1+attempt%3):
                p[k] = rng.choice([v for v in space[k] if v != p[k]])
            key = json.dumps(p, sort_keys=True)
            if key in seen:
                continue
            seen.add(key)
            yield p
            count += 1
            if count >= REFINE_PER_VARIANT:
                break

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
        for name in ('all_runs.csv', 'all_results.csv', 'best_results.csv', 'best_per_dataset.csv', 'best_params.json'):
            (SAVE/name).unlink(missing_ok=True)
        return
    best_rows = []
    best_json = {}
    rec_map = {r['experiment_id']: r for r in records}
    for dataset in sorted({r['dataset'] for r in all_rows}):
        rows = [r for r in all_rows if r['dataset'] == dataset]
        selected = {'overall': max(rows, key=rank_key),
                    'best_mean': max(rows, key=lambda r: (r['PUR_mean'], -r['PUR_std'], r['PUR'], -r['run_seed']))}
        for mode in ('none', 'vanilla', 'community'):
            subset = [r for r in rows if r['mode'] == mode]
            if subset:
                selected[mode] = max(subset, key=rank_key)
        for name, enabled in [('replace_diff', False), ('with_diff', True)]:
            subset = [r for r in rows if (r['lambda_diff'] > 0) == enabled]
            if subset:
                selected[name] = max(subset, key=rank_key)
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
    write_csv(SAVE/'best_mean_per_dataset.csv', [r for r in best_rows if r['category']=='best_mean'])
    history_dir = SAVE/'best_iterations'
    history_dir.mkdir(exist_ok=True)
    for dataset, entries in best_json.items():
        for category in ('overall', 'best_mean'):
            entry = entries[category]
            suffix = '' if category == 'overall' else '_mean'
            source = Path(entry['result_path'])/'loss.csv'
            if source.is_file():
                with source.open(encoding='utf-8-sig', newline='') as f:
                    history = [row for row in csv.DictReader(f) if int(row['run']) == entry['run']]
                write_csv(history_dir/f'{dataset}{suffix}_loss.csv', history)
            weights = Path(entry['diffusion_weights_path'])
            if weights.is_file():
                selected_weights = [r for r in json.loads(weights.read_text(encoding='utf-8')) if r['run']==entry['run']]
                atomic_json(history_dir/f'{dataset}{suffix}_weights.json', selected_weights)



def rank_key(row):
    # Select by single-run PUR; ties use group mean PUR, smaller std, then smaller seed.
    return (row['PUR'], row['PUR_mean'], -row['PUR_std'], -row['run_seed'])


def main():
    print('Starting gated statistics-guided prototype full-model search...', flush=True)
    if not (ROOT / 'Main_test.py').is_file():
        raise FileNotFoundError('Place script beside Main_test.py')
    config_source = ROOT/'TestModel'/'Config.py'
    if not config_source.is_file() or not all(k in config_source.read_text(encoding='utf-8') for k in ('lambda_proto', 'proto_temperature', 'stats_strength', 'gate_init')):
        raise RuntimeError('Install CADDNMF_gated_model.zip before running this search')
    (SAVE/'logs').mkdir(parents=True, exist_ok=True)
    datasets = DATASETS if DATASETS is not None else sorted(
        p.name for p in (ROOT/'Database').iterdir() if p.is_dir())
    datasets = [d for d in datasets if d.lower() != 'terroristrel' and all((ROOT/'Database'/d/f).is_file()
                                          for f in ('edge.txt', 'group.txt'))]
    if not datasets:
        raise RuntimeError('No valid datasets')
    broad = list(stage_one())
    model_files = [ROOT/'Main_test.py', *sorted((ROOT/'TestModel').glob('*.py')),
                   *[p for folder in ('Getgraph','Metrics') for p in sorted((ROOT/folder).glob('*.py'))]]
    signature = dict(datasets=datasets, fixed=FIXED, space=SPACE, broad=broad,
                     refine_top_k=REFINE_TOP_K, joint=JOINT, budget=REFINE_PER_VARIANT,
                     long_epochs=LONG_EPOCHS, long_top_k=LONG_TOP_K, search_seed=SEARCH_SEED,
                     policy_version=1,
                     model={str(p.relative_to(ROOT)): hashlib.sha256(p.read_bytes()).hexdigest() for p in model_files},
                     data={d:{f:hashlib.sha256((ROOT/'Database'/d/f).read_bytes()).hexdigest() for f in ('edge.txt','group.txt')} for d in datasets})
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
    upper = len(datasets)*(len(broad)+2*REFINE_PER_VARIANT+2*LONG_TOP_K)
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
        for dataset in datasets:
            print(f'\n=== {dataset} ===', flush=True)
            first = [r for p in broad
                     if (r := execute(dataset, p, FIXED['epochs'], 'broad')) is not None]
            second = [r for p in stage_two(first)
                      if (r := execute(dataset, p, FIXED['epochs'], 'refine')) is not None]
            if LONG_EPOCHS > FIXED['epochs']:
                for enabled in (False, True):
                    ranked = sorted([r for r in first+second if (r['params']['lambda_diff']>0)==enabled], key=record_rank, reverse=True)
                    for rec in ranked[:LONG_TOP_K]:
                        execute(dataset, rec['params'], LONG_EPOCHS, 'long')
    except KeyboardInterrupt:
        print('Interrupted; completed configurations cached. Run again to resume.', flush=True)
    finally:
        summarize(list(records.values()))
        print(f'Completed {len(records)} configurations. Results: {SAVE}', flush=True)


if __name__ == '__main__':
    SAVE.mkdir(parents=True, exist_ok=True)
    with (SAVE/'search.lock').open('a') as lock:
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            sys.exit('Another gated search is running in this directory.')
        def stop(signum, frame):
            raise KeyboardInterrupt
        signal.signal(signal.SIGTERM, stop)
        signal.signal(signal.SIGINT, stop)
        main()
