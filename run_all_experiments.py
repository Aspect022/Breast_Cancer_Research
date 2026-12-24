"""
Run the whole experiment plan (experiments.yaml) one dataset/task after another.

Each dataset/task is executed as a separate `run_pipeline.py` subprocess so a
crash, CUDA error or memory leak in one cannot take down the rest. Everything
is resumable: finished folds/models are skipped on re-launch.

    python run_all_experiments.py                 # core profile (default)
    RUN_PROFILE=full python run_all_experiments.py
    python run_all_experiments.py --only breakhis busbra

At the end all comparison tables are merged into outputs/ALL_RESULTS.csv.
"""

import argparse
import glob
import json
import os
import subprocess
import sys
import time

import pandas as pd
import yaml

ROOT = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, ROOT)


def load_yaml(path):
    with open(path, 'r', encoding='utf-8') as fh:
        return yaml.safe_load(fh)


def dataset_ready(name: str, data_status: dict) -> bool:
    if name == 'breakhis':
        return True  # run_pipeline parses the folder itself and fails loudly if missing
    from src.data.registry import DATASET_SPECS
    return os.path.exists(os.path.join(ROOT, DATASET_SPECS[name]['data_dir'], 'index.csv'))


def collect_results(output_dir: str) -> str:
    frames = []
    for path in sorted(glob.glob(os.path.join(output_dir, '*', 'comparison.csv'))):
        if os.sep + '_smoke' in path:
            continue
        try:
            frames.append(pd.read_csv(path))
        except Exception as exc:
            print(f"⚠ could not read {path}: {exc}")
    out = os.path.join(output_dir, 'ALL_RESULTS.csv')
    if frames:
        pd.concat(frames, ignore_index=True).to_csv(out, index=False)
    return out


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--plan', default='experiments.yaml')
    parser.add_argument('--config', default='config.yaml')
    parser.add_argument('--profile', default=os.environ.get('RUN_PROFILE', 'core'), choices=['core', 'full'])
    parser.add_argument('--only', nargs='+', default=None, help='restrict to these datasets')
    parser.add_argument('--smoke', action='store_true', help='pass --smoke to every run (quick check)')
    args = parser.parse_args()

    plan = load_yaml(os.path.join(ROOT, args.plan))
    cfg = load_yaml(os.path.join(ROOT, args.config))
    output_dir = cfg['output']['output_dir']
    status_path = os.path.join(ROOT, 'data', 'dataset_status.json')
    data_status = json.load(open(status_path)) if os.path.exists(status_path) else {}
    os.makedirs(os.path.join(ROOT, 'logs'), exist_ok=True)

    all_enabled = [k for k, v in (cfg.get('models') or {}).items() if (v or {}).get('enabled')]
    summary = []
    t0 = time.time()

    for exp in plan['experiments']:
        dataset, task = exp['dataset'], exp['task']
        if args.only and dataset not in args.only:
            continue
        set_name = 'full' if args.profile == 'full' else exp.get('models', 'core')
        models = plan['model_sets'][set_name]
        models = all_enabled if models == 'all' else models

        tag = f"{dataset}_{task}"
        if not dataset_ready(dataset, data_status):
            print(f"\n⏭  {tag}: dataset not prepared (see data/dataset_status.json) — skipped", flush=True)
            summary.append({'experiment': tag, 'status': 'skipped: dataset missing'})
            continue

        log_path = os.path.join(ROOT, 'logs', f'{tag}.log')
        cmd = [sys.executable, '-u', os.path.join(ROOT, 'run_pipeline.py'), '--config', args.config,
               '--dataset', dataset, '--task', task, '--models', *models]
        if args.smoke:
            cmd.append('--smoke')
        print(f"\n{'#' * 78}\n# {tag}: {len(models)} models  (log: {log_path})\n{'#' * 78}", flush=True)
        start = time.time()
        with open(log_path, 'a', encoding='utf-8') as log:
            log.write(f"\n\n===== {time.strftime('%F %T')} : {' '.join(cmd)}\n")
            log.flush()
            proc = subprocess.Popen(cmd, cwd=ROOT, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                                    text=True, encoding='utf-8', errors='replace', bufsize=1)
            failed_models = []
            for line in proc.stdout:
                sys.stdout.write(line)
                log.write(line)
                if 'ERROR running' in line:
                    failed_models.append(line.split('ERROR running', 1)[1].split(':')[0].strip())
            proc.wait()
        hours = (time.time() - start) / 3600
        status = 'ok' if proc.returncode == 0 and not failed_models else f'exit={proc.returncode} failed={failed_models}'
        summary.append({'experiment': tag, 'status': status, 'hours': round(hours, 2)})
        print(f"\n# {tag} finished in {hours:.2f} h — {status}", flush=True)
        collect_results(output_dir)

    out = collect_results(output_dir)
    # Re-run the significance analysis for every dataset/task (also covers a
    # run_pipeline subprocess that died before its own end-of-run analysis).
    try:
        sys.path.insert(0, os.path.join(ROOT, 'scripts'))
        from statistical_analysis import analyse
        refs = (cfg.get('analysis') or {}).get('stats_references')
        for d in sorted(glob.glob(os.path.join(output_dir, '*'))):
            if os.path.isdir(d) and not os.path.basename(d).startswith('_'):
                try:
                    analyse(d, refs)
                except Exception as exc:
                    print(f"⚠ statistics failed for {d}: {exc}")
    except Exception as exc:
        print(f"⚠ statistical analysis unavailable: {exc}")
    print(f"\n{'=' * 78}\nALL EXPERIMENTS DONE in {(time.time() - t0) / 3600:.1f} h")
    for row in summary:
        print(f"  {row['experiment']:<22} {row['status']}  {row.get('hours', '')}")
    print(f"Merged results: {out}")
    with open(os.path.join(ROOT, 'logs', 'experiments_summary.json'), 'w') as fh:
        json.dump(summary, fh, indent=2)


if __name__ == '__main__':
    main()
