"""Search CADDNMF configurations; select the single run with highest PUR per dataset."""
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
SAVE = ROOT / 'Log' / 'GridSearch_FullModel'
# None discovers every dataset containing edge.txt and group.txt.
DATASETS = None
FIXED = dict(
    epochs=400, pre_iterations=100, warmup_epochs=50,
    learning_rate=0.005, weight_decay=0.0, times=3,
    seed=42, device="cuda", print_interval=100
)
SEARCH = dict(
    alpha=[0.1, 0.3, 0.5, 0.7, 0.9],
    rho=[0.1, 0.5, 0.9],
    diffusion_steps=[2],
    lambda_diff=[0.01, 0.1],
    lambda_mod=[0.01, 0.1, 1.0],
    lambda_reg=[0.01, 0.1]
)
RUN_BASELINE = False
RUN_VANILLA = False
JOINT = False
METRICS = ['ACC', 'NMI', 'ARI', 'AMI', 'PUR', 'F_score', 'Pair_F1']


def combinations():
    if RUN_BASELINE:
        yield dict(mode='none', alpha=1.0, rho=1.0, diffusion_steps=0,
                   lambda_diff=0.0, lambda_mod=0.0, lambda_reg=0.0)
    if RUN_VANILLA:
        space = {**SEARCH, 'rho': [1.0]}
        for values in itertools.product(*space.values()):
            yield dict(mode='vanilla', **dict(zip(space, values)))
    for values in itertools.product(*SEARCH.values()):
        yield dict(mode='community', **dict(zip(SEARCH, values)))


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


def experiment_id(dataset, params):
    payload = dict(dataset=dataset, **params, **FIXED, joint=JOINT)
    return hashlib.sha256(json.dumps(payload, sort_keys=True).encode()).hexdigest()[:20]


def run_experiment(dataset, params, eid):
    cmd = [sys.executable, '-u', str(ROOT / 'Main_test.py'), '--data', dataset]
    for key, value in {**params, **FIXED}.items():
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
    data = json.loads((out / 'results.json').read_text(encoding='utf-8'))
    runs = data['runs']
    if len(runs) != FIXED['times']:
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
            rec = next(r for r in records if r['experiment_id'] == row['experiment_id'])
            best_json[dataset][category] = dict(
                params=rec['params'], training_config=rec['training_config'],
                run=row['run'], seed=row['run_seed'],
                metrics={m: row[m] for m in METRICS},
                summary={m: {'mean': row[m+'_mean'], 'std': row[m+'_std']} for m in METRICS},
                result_path=row['result_path'], experiment_id=row['experiment_id'])
    write_csv(SAVE/'all_runs.csv', all_rows)
    write_csv(SAVE/'all_results.csv', config_rows)
    write_csv(SAVE/'best_results.csv', best_rows)
    write_csv(SAVE/'best_per_dataset.csv', [r for r in best_rows if r['category']=='overall'])
    atomic_json(SAVE/'best_params.json', best_json)


def rank_key(row):
    # Select by single-run PUR; ties use group mean PUR, smaller std, then smaller seed.
    return (row['PUR'], row['PUR_mean'], -row['PUR_std'], -row['run_seed'])


def main():
    print('Starting full-model grid search...', flush=True)
    if not (ROOT / 'Main_test.py').is_file():
        raise FileNotFoundError('Place GridSearch.py beside Main_test.py')
    (SAVE/'logs').mkdir(parents=True, exist_ok=True)
    cache = SAVE/'experiments'
    cache.mkdir(exist_ok=True)
    datasets = DATASETS if DATASETS is not None else sorted(
        p.name for p in (ROOT/'Database').iterdir() if p.is_dir())
    datasets = [d for d in datasets if all((ROOT/'Database'/d/f).is_file()
                                          for f in ('edge.txt', 'group.txt'))]
    params_list = list(combinations())
    tasks = [(d,p,experiment_id(d,p)) for d in datasets for p in params_list]
    if not tasks:
        raise RuntimeError('No valid datasets or parameter combinations')
    records = []
    failures = []
    failure_path = SAVE / 'failed_results.csv'
    if failure_path.exists():
        with failure_path.open(encoding='utf-8-sig', newline='') as f:
            failures = list(csv.DictReader(f))
    print(f'Datasets: {datasets}; configurations: {len(tasks)}; runs: {len(tasks)*FIXED["times"]}')
    # Only include records matching this search space and training configuration.
    for _,_,eid in tasks:
        path = cache/f'{eid}.json'
        if path.exists():
            records.append(json.loads(path.read_text(encoding='utf-8')))
    done = {r['experiment_id'] for r in records}
    summarize(records)
    try:
        for i,(dataset,params,eid) in enumerate(tasks,1):
            if eid in done:
                continue
            print(f'\n[{i}/{len(tasks)}] {dataset} {params}', flush=True)
            try:
                rec = run_experiment(dataset,params,eid)
            except Exception as e:
                failures.append(dict(dataset=dataset, experiment_id=eid, **params, error=str(e)))
                write_csv(SAVE/'failed_results.csv', failures)
                print(f'Failed: {e}', flush=True)
                continue
            atomic_json(cache/f'{eid}.json', rec)
            records.append(rec)
            done.add(eid)
            summarize(records)
    except KeyboardInterrupt:
        print('\nInterrupted; completed experiments saved. Run again to resume.')
    finally:
        summarize(records)
        print(f'Completed {len(done)}/{len(tasks)} configurations. Results: {SAVE}')


if __name__ == '__main__':
    main()
