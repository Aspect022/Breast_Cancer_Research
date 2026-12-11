"""
Download + index every image dataset used by run_pipeline.py.

    python scripts/prepare_datasets.py                      # all datasets
    python scripts/prepare_datasets.py --datasets busi bach # a subset

For each dataset this writes ``<data_dir>/index.csv`` with the columns

    path, label_binary, label_multi (optional), patient_id

and a ``.ready`` marker, so the training code never has to know how the
original archive was organised. Already-prepared datasets are skipped.

Sources (all verified Dec 2026):
    breakhis   Kaggle  ambarish/breakhis  (official UFPR zip as fallback)
    busi       Kaggle  aryashah2k/breast-ultrasound-images-dataset
    busbra     Zenodo  record 7730709  (BUSBRA.zip, 134 MB)
    cbis_ddsm  Kaggle  awsaf49/cbis-ddsm-breast-cancer-image-dataset (~6 GB)
    idc        Kaggle  paultimothymooney/breast-histopathology-images (~3 GB)
    bach       Zenodo  record 3632035  (ICIAR2018_BACH_Challenge.zip, 10.4 GB)
    pcam       Zenodo  record 2546921  (valid+test splits, ~1.6 GB)

Kaggle: public datasets download through kagglehub; if the server has
~/.kaggle/kaggle.json (or KAGGLE_USERNAME/KAGGLE_KEY) it is used automatically.

A failure in one dataset is logged and the others continue. The summary is
written to data/dataset_status.json. Exit code is non-zero only with --strict.
"""

from __future__ import annotations

import argparse
import glob
import io
import json
import os
import re
import shutil
import sys
import time
import traceback
import urllib.request
import zipfile
from typing import Dict, List, Optional

import numpy as np
import pandas as pd

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
from src.data.registry import DATASET_SPECS  # noqa: E402

DATA_ROOT = os.path.join(ROOT, 'data')
DOWNLOADS = os.path.join(DATA_ROOT, '_downloads')
os.environ.setdefault('KAGGLEHUB_CACHE', os.path.join(DOWNLOADS, 'kagglehub'))


# ─────────────────────────────────────────────
# Download helpers
# ─────────────────────────────────────────────

def log(msg: str) -> None:
    print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)


def http_download(url: str, out_path: str, expected_size: Optional[int] = None, retries: int = 8) -> str:
    """Resumable HTTP download with retries."""
    os.makedirs(os.path.dirname(out_path), exist_ok=True)
    if os.path.exists(out_path) and (expected_size is None or os.path.getsize(out_path) == expected_size):
        log(f"  already downloaded: {out_path}")
        return out_path
    part = out_path + '.part'
    for attempt in range(1, retries + 1):
        try:
            start = os.path.getsize(part) if os.path.exists(part) else 0
            headers = {'User-Agent': 'python-urllib'}
            if start:
                headers['Range'] = f'bytes={start}-'
            req = urllib.request.Request(url, headers=headers)
            with urllib.request.urlopen(req, timeout=120) as resp:
                mode = 'ab' if start and resp.status == 206 else 'wb'
                done = start if mode == 'ab' else 0
                last = time.time()
                with open(part, mode) as fh:
                    while True:
                        chunk = resp.read(1 << 22)
                        if not chunk:
                            break
                        fh.write(chunk)
                        done += len(chunk)
                        if time.time() - last > 30:
                            total = f"/{expected_size / 1e9:.2f} GB" if expected_size else ''
                            log(f"    {os.path.basename(out_path)}: {done / 1e9:.2f}{total}")
                            last = time.time()
            if expected_size is not None and os.path.getsize(part) != expected_size:
                raise IOError(f"size mismatch {os.path.getsize(part)} != {expected_size}")
            os.replace(part, out_path)
            return out_path
        except Exception as exc:
            log(f"  download attempt {attempt}/{retries} failed: {exc}")
            time.sleep(min(300, 15 * attempt))
    raise RuntimeError(f"Could not download {url}")


def zenodo_download(record: str, filename: str, out_dir: str) -> str:
    meta = json.loads(urllib.request.urlopen(f"https://zenodo.org/api/records/{record}", timeout=60).read())
    for f in meta.get('files', []):
        if f['key'] == filename:
            return http_download(f['links']['self'], os.path.join(out_dir, filename), expected_size=f['size'])
    raise FileNotFoundError(f"{filename} not in Zenodo record {record}")


def kaggle_download(slug: str) -> str:
    """Download a Kaggle dataset and return the extracted directory."""
    try:
        import kagglehub
        log(f"  kagglehub.dataset_download('{slug}')")
        return kagglehub.dataset_download(slug)
    except Exception as exc:
        log(f"  kagglehub failed ({exc}); trying the kaggle API")
    from kaggle.api.kaggle_api_extended import KaggleApi
    api = KaggleApi()
    api.authenticate()
    out = os.path.join(DOWNLOADS, 'kaggle', slug.replace('/', '__'))
    os.makedirs(out, exist_ok=True)
    api.dataset_download_files(slug, path=out, unzip=True, quiet=False)
    return out


def write_index(name: str, df: pd.DataFrame, data_dir: str) -> Dict:
    os.makedirs(data_dir, exist_ok=True)
    df = df.drop_duplicates(subset=['path']).reset_index(drop=True)
    missing = ~df['path'].map(lambda p: os.path.exists(p if os.path.isabs(p) else os.path.join(data_dir, p)))
    if missing.any():
        log(f"  dropping {int(missing.sum())} index rows whose files do not exist")
        df = df[~missing].reset_index(drop=True)
    if len(df) == 0:
        raise RuntimeError(f"{name}: no images indexed")
    df.to_csv(os.path.join(data_dir, 'index.csv'), index=False)
    with open(os.path.join(data_dir, '.ready'), 'w') as fh:
        fh.write(time.strftime('%F %T'))
    summary = {
        'images': int(len(df)),
        'patients': int(df['patient_id'].nunique()),
        'binary_counts': {str(k): int(v) for k, v in df['label_binary'].value_counts().sort_index().items()},
    }
    if 'label_multi' in df.columns:
        summary['multi_counts'] = {str(int(k)): int(v) for k, v in df['label_multi'].dropna().value_counts().sort_index().items()}
    log(f"  {name}: {summary}")
    return summary


def find_dirs(root: str, name: str) -> List[str]:
    hits = []
    for dirpath, dirnames, _ in os.walk(root):
        for d in dirnames:
            if d.lower() == name.lower():
                hits.append(os.path.join(dirpath, d))
    return hits


def count_png(root: str) -> int:
    n = 0
    for _, _, files in os.walk(root):
        n += sum(1 for f in files if f.lower().endswith('.png'))
    return n


# ─────────────────────────────────────────────
# Dataset preparers
# ─────────────────────────────────────────────

def prepare_breakhis(data_dir: str) -> Dict:
    """BreakHis uses directory parsing at train time; just make sure it exists."""
    if count_png(data_dir) >= 7000:
        log(f"  BreakHis present ({count_png(data_dir)} PNGs)")
        return {'images': count_png(data_dir)}
    src = None
    try:
        dl = kaggle_download('ambarish/breakhis')
        candidates = [d for d in find_dirs(dl, 'histology_slides')]
        # choose the candidate tree with a complete image count
        candidates = sorted(candidates, key=lambda d: abs(count_png(d) - 7909))
        if candidates:
            src = os.path.dirname(candidates[0])
    except Exception as exc:
        log(f"  Kaggle BreakHis failed: {exc}; trying the official UFPR archive")
        archive = http_download(
            'http://www.inf.ufpr.br/vri/databases/BreaKHis_v1.tar.gz',
            os.path.join(DOWNLOADS, 'BreaKHis_v1.tar.gz'))
        import tarfile
        with tarfile.open(archive) as tf:
            tf.extractall(os.path.join(DOWNLOADS, 'breakhis_official'))
        hits = find_dirs(os.path.join(DOWNLOADS, 'breakhis_official'), 'histology_slides')
        src = os.path.dirname(hits[0]) if hits else None
    if src is None:
        raise RuntimeError('Could not locate BreakHis histology_slides folder after download')
    os.makedirs(os.path.dirname(data_dir), exist_ok=True)
    if os.path.islink(data_dir) or (os.path.isdir(data_dir) and not os.listdir(data_dir)):
        if os.path.islink(data_dir):
            os.unlink(data_dir)
        else:
            os.rmdir(data_dir)
    if not os.path.exists(data_dir):
        try:
            os.symlink(os.path.abspath(src), data_dir, target_is_directory=True)
        except OSError:
            shutil.copytree(src, data_dir)
    n = count_png(data_dir)
    log(f"  BreakHis ready at {data_dir} ({n} PNGs)")
    if n < 7000:
        raise RuntimeError(f'BreakHis incomplete ({n} PNGs)')
    return {'images': n}


def prepare_busi(data_dir: str) -> Dict:
    dl = kaggle_download('aryashah2k/breast-ultrasound-images-dataset')
    rows = []
    class_map = {'normal': 0, 'benign': 1, 'malignant': 2}
    for path in glob.glob(os.path.join(dl, '**', '*.png'), recursive=True):
        name = os.path.basename(path).lower()
        if '_mask' in name:
            continue
        cls = os.path.basename(os.path.dirname(path)).lower()
        if cls not in class_map:
            continue
        rows.append({
            'path': os.path.abspath(path),
            'label_binary': int(cls == 'malignant'),
            'label_multi': class_map[cls],
            # BUSI has no patient IDs -> each image is its own group
            'patient_id': f'busi_{cls}_{os.path.splitext(name)[0]}',
        })
    return write_index('busi', pd.DataFrame(rows), data_dir)


def prepare_busbra(data_dir: str) -> Dict:
    raw = os.path.join(data_dir, 'raw')
    csvs = glob.glob(os.path.join(raw, '**', 'bus_data.csv'), recursive=True)
    if not csvs:
        archive = zenodo_download('7730709', 'BUSBRA.zip', DOWNLOADS)
        with zipfile.ZipFile(archive) as zf:
            zf.extractall(raw)
        csvs = glob.glob(os.path.join(raw, '**', 'bus_data.csv'), recursive=True)
    meta = pd.read_csv(csvs[0])
    img_dir = os.path.join(os.path.dirname(csvs[0]), 'Images')
    df = pd.DataFrame({
        'path': [os.path.relpath(os.path.join(img_dir, f'{i}.png'), data_dir) for i in meta['ID']],
        'label_binary': (meta['Pathology'].str.strip().str.lower() == 'malignant').astype(int),
        'patient_id': 'busbra_' + meta['Case'].astype(str),
    })
    return write_index('busbra', df, data_dir)


def prepare_cbis_ddsm(data_dir: str) -> Dict:
    dl = kaggle_download('awsaf49/cbis-ddsm-breast-cancer-image-dataset')
    csv_dir = find_dirs(dl, 'csv')
    csv_dir = csv_dir[0] if csv_dir else dl
    jpeg_root = os.path.dirname(csv_dir)

    dicom = pd.read_csv(os.path.join(csv_dir, 'dicom_info.csv'))
    dicom = dicom[dicom['SeriesDescription'].fillna('').isin(['cropped images', 'ROI mask images', ''])]
    dicom = dicom.assign(
        local=dicom['image_path'].astype(str).str.replace(r'^CBIS-DDSM/', '', regex=True)
        .map(lambda p: os.path.join(jpeg_root, p)),
        area=dicom['Rows'].fillna(1e9) * dicom['Columns'].fillna(1e9),
    )
    dicom = dicom[dicom['local'].map(os.path.exists)]

    cases = []
    for fn in ['mass_case_description_train_set.csv', 'mass_case_description_test_set.csv',
               'calc_case_description_train_set.csv', 'calc_case_description_test_set.csv']:
        c = pd.read_csv(os.path.join(csv_dir, fn))
        c['key'] = c['cropped image file path'].astype(str).str.strip().str.split('/').str[0]
        cases.append(c[['key', 'patient_id', 'pathology']])
    cases = pd.concat(cases).drop_duplicates('key')

    # For every abnormality key pick the smallest image among the candidates:
    # the ROI crop is a small patch, the ROI mask is full-mammogram sized.
    # (CBIS-DDSM is known to mislabel crop vs. mask series descriptions.)
    best = dicom.sort_values('area').drop_duplicates('PatientID')
    merged = cases.merge(best[['PatientID', 'local']], left_on='key', right_on='PatientID', how='inner')
    log(f"  CBIS-DDSM: {len(cases)} abnormalities, {len(merged)} matched to ROI-crop JPEGs")
    if len(merged) < 0.8 * len(cases):
        raise RuntimeError(f'CBIS-DDSM: only {len(merged)}/{len(cases)} crops matched; layout changed?')
    df = pd.DataFrame({
        'path': merged['local'].map(os.path.abspath),
        'label_binary': (merged['pathology'].str.upper() == 'MALIGNANT').astype(int),
        'patient_id': 'cbis_' + merged['patient_id'].astype(str),
    })
    return write_index('cbis_ddsm', df, data_dir)


IDC_RE = re.compile(r'^(\d+)_idx5_x\d+_y\d+_class([01])\.png$', re.IGNORECASE)


def prepare_idc(data_dir: str) -> Dict:
    dl = kaggle_download('paultimothymooney/breast-histopathology-images')
    rows, seen = [], set()
    for dirpath, _, files in os.walk(dl):
        for f in files:
            m = IDC_RE.match(f)
            if not m or f in seen:  # the archive ships a duplicate copy of every patch
                continue
            seen.add(f)
            rows.append({
                'path': os.path.abspath(os.path.join(dirpath, f)),
                'label_binary': int(m.group(2)),
                'patient_id': f'idc_{m.group(1)}',
            })
    return write_index('idc', pd.DataFrame(rows), data_dir)


BACH_CLASSES = {'normal': 0, 'benign': 1, 'insitu': 2, 'invasive': 3}


def prepare_bach(data_dir: str) -> Dict:
    from PIL import Image
    img_dir = os.path.join(data_dir, 'photos')
    if len(glob.glob(os.path.join(img_dir, '*', '*.png'))) < 400:
        archive = zenodo_download('3632035', 'ICIAR2018_BACH_Challenge.zip', DOWNLOADS)
        with zipfile.ZipFile(archive) as zf:
            members = [m for m in zf.namelist()
                       if '/photos/' in m.lower() and m.lower().endswith('.tif')]
            log(f"  BACH: extracting + downsizing {len(members)} microscopy images")
            for m in members:
                cls = m.split('/')[-2].lower()
                if cls not in BACH_CLASSES:
                    continue
                out = os.path.join(img_dir, cls, os.path.splitext(os.path.basename(m))[0] + '.png')
                if os.path.exists(out):
                    continue
                os.makedirs(os.path.dirname(out), exist_ok=True)
                with zf.open(m) as fh:
                    im = Image.open(io.BytesIO(fh.read())).convert('RGB')
                im.thumbnail((1024, 1024))  # 2048x1536 -> 1024x768 (models use 224 anyway)
                im.save(out)
        if os.environ.get('KEEP_ARCHIVES', '0') != '1':
            os.remove(archive)
    rows = []
    for cls, label in BACH_CLASSES.items():
        for p in sorted(glob.glob(os.path.join(img_dir, cls, '*.png'))):
            rows.append({
                'path': os.path.relpath(p, data_dir),
                'label_binary': int(label >= 2),
                'label_multi': label,
                'patient_id': f'bach_{cls}_{os.path.basename(p)}',  # no patient IDs released
            })
    return write_index('bach', pd.DataFrame(rows), data_dir)


def prepare_pcam(data_dir: str, max_samples: int = DATASET_SPECS['pcam']['max_samples'], seed: int = 42) -> Dict:
    import gzip
    import h5py
    from PIL import Image
    img_dir = os.path.join(data_dir, 'images')
    index_rows = []
    rng = np.random.default_rng(seed)
    for split in ['valid', 'test']:
        files = {}
        for part in ['x', 'y']:
            gz = zenodo_download('2546921', f'camelyonpatch_level_2_split_{split}_{part}.h5.gz', DOWNLOADS)
            h5 = gz[:-3]
            if not os.path.exists(h5):
                log(f"  decompressing {os.path.basename(gz)}")
                with gzip.open(gz, 'rb') as src, open(h5 + '.part', 'wb') as dst:
                    shutil.copyfileobj(src, dst, length=1 << 24)
                os.replace(h5 + '.part', h5)
            files[part] = h5
        meta_path = zenodo_download('2546921', f'camelyonpatch_level_2_split_{split}_meta.csv', DOWNLOADS)
        meta = pd.read_csv(meta_path)
        with h5py.File(files['y'], 'r') as fy:
            y = fy['y'][:].reshape(-1).astype(int)
        keep = np.sort(rng.choice(len(y), size=min(len(y), max_samples // 2), replace=False))
        log(f"  PCam {split}: writing {len(keep)} of {len(y)} patches as PNG")
        os.makedirs(os.path.join(img_dir, split), exist_ok=True)
        with h5py.File(files['x'], 'r') as fx:
            x = fx['x']
            for start in range(0, len(keep), 4096):
                idx = keep[start:start + 4096]
                block = x[idx]
                for i, arr in zip(idx, block):
                    out = os.path.join(img_dir, split, f'{i:06d}.png')
                    if not os.path.exists(out):
                        Image.fromarray(arr).save(out)
                    index_rows.append({
                        'path': os.path.relpath(out, data_dir),
                        'label_binary': int(y[i]),
                        'patient_id': f"pcam_{meta.loc[i, 'wsi']}",
                    })
    return write_index('pcam', pd.DataFrame(index_rows), data_dir)


PREPARERS = {
    'breakhis': prepare_breakhis,
    'busi': prepare_busi,
    'busbra': prepare_busbra,
    'cbis_ddsm': prepare_cbis_ddsm,
    'idc': prepare_idc,
    'bach': prepare_bach,
    'pcam': prepare_pcam,
}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--datasets', nargs='+', default=list(PREPARERS))
    parser.add_argument('--force', action='store_true', help='rebuild index.csv even if .ready exists')
    parser.add_argument('--strict', action='store_true', help='exit non-zero if any dataset fails')
    args = parser.parse_args()

    os.makedirs(DOWNLOADS, exist_ok=True)
    status_path = os.path.join(DATA_ROOT, 'dataset_status.json')
    status = json.load(open(status_path)) if os.path.exists(status_path) else {}

    failed = []
    for name in args.datasets:
        if name not in PREPARERS:
            log(f"Unknown dataset {name}; skipping")
            continue
        data_dir = os.path.join(ROOT, DATASET_SPECS[name]['data_dir'])
        log(f"=== {name}: {DATASET_SPECS[name]['title']} -> {data_dir}")
        if name != 'breakhis' and not args.force and os.path.exists(os.path.join(data_dir, '.ready')):
            log("  already prepared (.ready present)")
            status[name] = {**status.get(name, {}), 'ok': True}
            continue
        try:
            summary = PREPARERS[name](data_dir)
            status[name] = {'ok': True, **summary, 'prepared_at': time.strftime('%F %T')}
        except Exception as exc:
            traceback.print_exc()
            log(f"  FAILED {name}: {exc}")
            status[name] = {'ok': False, 'error': str(exc)[:500]}
            failed.append(name)
        with open(status_path, 'w') as fh:
            json.dump(status, fh, indent=2)

    log(f"Dataset status written to {status_path}")
    ok = [k for k, v in status.items() if v.get('ok')]
    log(f"Ready: {ok} | Failed: {failed}")
    if failed and args.strict:
        sys.exit(1)


if __name__ == '__main__':
    main()
