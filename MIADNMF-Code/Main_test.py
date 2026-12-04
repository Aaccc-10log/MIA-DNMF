import argparse
import csv
import json
import random
from pathlib import Path
from datetime import datetime
import numpy as np
import torch
from sklearn.metrics.cluster import pair_confusion_matrix
from Getgraph.dataset import Dataset
from Metrics.evaluate import clusterscores
from TestModel import CADDNMF, get_config
from TestModel.Config import DEFAULT_CONFIG

ROOT = Path(__file__).resolve().parent


def set_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def train(model, optimizer, use_diffusion):
    model.train()
    optimizer.zero_grad(set_to_none=True)
    loss, info = model.loss(model(use_diffusion))
    if not torch.isfinite(loss):
        raise FloatingPointError('Non-finite loss; try a smaller learning rate')
    loss.backward()
    optimizer.step()
    model.project_nonnegative()
    return info


@torch.no_grad()
def evaluate(model, graph, use_diffusion):
    model.eval()
    pred = model.predict(use_diffusion).cpu().numpy()
    target = graph.L.detach().cpu().numpy().reshape(-1).astype(np.int64)
    scores = clusterscores(pred, target.copy())
    tn, fp, fn, tp = pair_confusion_matrix(target, pred).ravel()
    den = 2*tp + fp + fn
    scores['Pair_F1'] = 2*tp / den if den else 0.0
    return {k: float(v) for k, v in scores.items()}


def run_experiment(graph, config, seed):
    set_seed(seed)
    model = CADDNMF(graph.A, config).to(graph.A.device)
    optimizer = torch.optim.Adam(model.parameters(), lr=config['learning_rate'],
                                 weight_decay=config['weight_decay'])
    history = []
    for epoch in range(config['epochs']):
        active = epoch >= config['warmup_epochs'] and config['mode'] != 'none'
        info = train(model, optimizer, active)
        history.append({'epoch': epoch+1, 'diffusion': active, **info})
        if (epoch+1) % config['print_interval'] == 0 or epoch+1 == config['epochs']:
            print(f"seed={seed} epoch={epoch+1:04d} loss={info['total']:.6f} rec={info['rec']:.6f} proto={info['proto']:.6f} diffusion={active}")
    active = config['epochs'] > config['warmup_epochs'] and config['mode'] != 'none'
    return evaluate(model, graph, active), history, model.diffusion_diagnostics(active)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--data', default='karate')
    parser.add_argument('--mode', choices=['none','vanilla','community','all'], default=None)
    parser.add_argument('--device', default='auto')
    parser.add_argument('--joint', action='store_true', help='Differentiate through edge weights and adaptive routing Q')
    parser.add_argument('--diffusion_type', choices=['fixed', 'adaptive', 'stats'], default=None)
    parser.add_argument('--hidden_layers', nargs='*', type=int)
    for k, v in DEFAULT_CONFIG.items():
        if k not in ('data','mode','detach','diffusion_type'):
            parser.add_argument('--'+k, type=type(v), default=None)
    args = parser.parse_args()
    config = get_config(args.data)
    for k in DEFAULT_CONFIG:
        if k != 'detach' and getattr(args, k, None) is not None:
            config[k] = getattr(args, k)
    config['detach'] = not args.joint
    if config['diffusion_type'] in ('adaptive', 'stats') and args.diffusion_steps is None:
        config['diffusion_steps'] = 4
    if config['diffusion_type'] in ('adaptive', 'stats') and config['mode'] != 'none' and config['diffusion_steps'] < 1:
        parser.error('adaptive diffusion requires diffusion_steps >= 1')
    if not np.isfinite(config['lambda_proto']) or config['lambda_proto'] < 0 or not np.isfinite(config['proto_temperature']) or config['proto_temperature'] <= 0:
        parser.error('Invalid prototype loss weight or temperature')
    if config['stats_hidden'] < 1 or not np.isfinite(config['stats_strength']) or config['stats_strength'] < 0:
        parser.error('Invalid statistics routing parameters')
    if config['diffusion_type'] == 'stats' and config['stats_strength'] <= 0:
        parser.error('stats mode requires positive stats_strength')
    if args.hidden_layers is not None:
        config['hidden_layers'] = args.hidden_layers
    if min(config['times'], config['epochs'], config['pre_iterations'], config['print_interval']) < 1 or config['warmup_epochs'] < 0:
        parser.error('Invalid iteration counts')
    if config['mode'] != 'none' and config['warmup_epochs'] >= config['epochs']:
        parser.error('warmup_epochs must be smaller than epochs for diffusion experiments')
    device = torch.device(('cuda' if torch.cuda.is_available() else 'cpu') if args.device == 'auto' else args.device)
    graph = Dataset({'graph_file': str(ROOT/'Database'/args.data/'edge.txt'),
                     'label_file': str(ROOT/'Database'/args.data/'group.txt'), 'device': device})
    config['layers'] = sorted(set(r for r in config['hidden_layers'] if graph.num_classes < r < graph.num_nodes), reverse=True) + [graph.num_classes]
    config['device'] = str(device)
    modes = ['none','vanilla','community'] if config['mode'] == 'all' else [config['mode']]
    stamp = datetime.now().strftime('%Y%m%d_%H%M%S_%f')
    for mode in modes:
        cfg = {**config, 'mode': mode}
        print(f"\nDataset={args.data} mode={mode} layers={cfg['layers']} device={device}")
        results, histories, diagnostics = [], [], []
        for run in range(cfg['times']):
            scores, history, diagnostic = run_experiment(graph, cfg, cfg['seed']+run)
            results.append(scores)
            histories.extend({'run': run+1, **row} for row in history)
            print(f'Run {run+1}: {scores}')
            if diagnostic is not None:
                diagnostics.append({'run': run+1, 'seed': cfg['seed']+run, **diagnostic})
                print('Effective orders:', [round(x, 4) for x in diagnostic['effective_order']])
        summary = {k: {'mean': float(np.mean([r[k] for r in results])),
                       'std': float(np.std([r[k] for r in results]))} for k in results[0]}
        for k, v in summary.items():
            print(f"{k:10s}: {v['mean']:.4f} ± {v['std']:.4f}")
        out = ROOT/'Log'/('CADDNMF_Stats' if cfg['diffusion_type'] == 'stats' else 'CADDNMF_Prototype' if cfg['lambda_proto'] > 0 else ('CADDNMF_Adaptive' if cfg['diffusion_type'] == 'adaptive' else 'CADDNMF'))/args.data/mode/stamp
        out.mkdir(parents=True, exist_ok=True)
        (out/'config.json').write_text(json.dumps(cfg, indent=2), encoding='utf-8')
        (out/'results.json').write_text(json.dumps({'runs': results, 'summary': summary}, indent=2), encoding='utf-8')
        if diagnostics:
            (out/'diffusion_weights.json').write_text(json.dumps(diagnostics, indent=2), encoding='utf-8')
        with (out/'loss.csv').open('w', newline='', encoding='utf-8') as f:
            writer = csv.DictWriter(f, fieldnames=list(histories[0]))
            writer.writeheader()
            writer.writerows(histories)
        print('Saved:', out)


if __name__ == '__main__':
    main()
