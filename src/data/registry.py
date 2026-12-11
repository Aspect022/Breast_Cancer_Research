"""
Image dataset registry for the breast-cancer model zoo.

Every dataset is reduced to the same table format so that ALL models
(CNN, transformer, quantum, fusion, TBCA) run on it unchanged:

    path        absolute/relative path to an image file (any PIL format)
    label       integer class id for the requested task
    patient_id  grouping key used for patient-level CV (no patient leakage)

The only "pre-processing layer" a new modality needs is in the shared
transform: every image is converted to RGB (grayscale ultrasound and
mammography are replicated to 3 channels) and resized to 224x224 with
ImageNet normalisation, which is what all pretrained backbones expect.

Non-BreakHis datasets are downloaded and indexed by
``scripts/prepare_datasets.py`` into ``<data_dir>/index.csv``.
"""

from __future__ import annotations

import os
from typing import Dict, List, Optional

import pandas as pd

BREAKHIS_8CLASS_NAMES = [
    'Adenosis', 'Fibroadenoma', 'Phyllodes', 'Tubular_Adenoma',
    'Ductal_Carcinoma', 'Lobular_Carcinoma', 'Mucinous_Carcinoma', 'Papillary_Carcinoma',
]

DATASET_SPECS: Dict[str, Dict] = {
    'breakhis': {
        'title': 'BreakHis (histopathology, 82 patients, 7,909 images)',
        'modality': 'histopathology',
        'data_dir': 'data/BreaKHis_v1',
        'tasks': {
            'binary': ['Benign', 'Malignant'],
            'multi': BREAKHIS_8CLASS_NAMES,
        },
    },
    'busi': {
        'title': 'BUSI breast ultrasound (780 images; normal/benign/malignant)',
        'modality': 'ultrasound',
        'data_dir': 'data/BUSI',
        'tasks': {
            'binary': ['Non-malignant', 'Malignant'],
            'multi': ['Normal', 'Benign', 'Malignant'],
        },
    },
    'busbra': {
        'title': 'BUS-BRA breast ultrasound (1,875 images, 1,064 patients)',
        'modality': 'ultrasound',
        'data_dir': 'data/BUSBRA',
        'tasks': {'binary': ['Benign', 'Malignant']},
    },
    'cbis_ddsm': {
        'title': 'CBIS-DDSM mammography ROI crops (mass + calcification)',
        'modality': 'mammography',
        'data_dir': 'data/CBIS-DDSM',
        'tasks': {'binary': ['Benign', 'Malignant']},
    },
    'idc': {
        'title': 'IDC breast histopathology patches (Janowczyk; 279 patients)',
        'modality': 'histopathology',
        'data_dir': 'data/IDC',
        'tasks': {'binary': ['IDC-negative', 'IDC-positive']},
        'max_samples': 10000,  # 277k patches in total -> label-stratified cap (edit to change)
    },
    'bach': {
        'title': 'BACH / ICIAR-2018 microscopy (400 images, 4 classes)',
        'modality': 'histopathology',
        'data_dir': 'data/BACH',
        'tasks': {
            'binary': ['Non-malignant', 'Malignant'],
            'multi': ['Normal', 'Benign', 'InSitu', 'Invasive'],
        },
    },
    'pcam': {
        'title': 'PatchCamelyon (lymph-node metastasis patches, Camelyon16 slides)',
        'modality': 'histopathology',
        'data_dir': 'data/PCam',
        'tasks': {'binary': ['Normal', 'Metastasis']},
        'max_samples': 10000,
    },
}

SUPPORTED_DATASETS = list(DATASET_SPECS.keys())


def get_class_names(dataset: str, task: str) -> List[str]:
    spec = DATASET_SPECS.get(dataset)
    if spec is None:
        raise ValueError(f"Unknown dataset '{dataset}'. Choose from {SUPPORTED_DATASETS}")
    if task not in spec['tasks']:
        raise ValueError(f"Dataset '{dataset}' has no task '{task}'. Available: {list(spec['tasks'])}")
    return spec['tasks'][task]


def default_data_dir(dataset: str) -> str:
    return DATASET_SPECS[dataset]['data_dir']


def load_index_table(dataset: str, data_dir: str, task: str) -> pd.DataFrame:
    """Load ``index.csv`` written by scripts/prepare_datasets.py."""
    index_path = os.path.join(data_dir, 'index.csv')
    if not os.path.exists(index_path):
        raise FileNotFoundError(
            f"{index_path} not found. Run: python scripts/prepare_datasets.py --datasets {dataset}"
        )
    df = pd.read_csv(index_path)
    label_col = 'label_binary' if task == 'binary' else 'label_multi'
    if label_col not in df.columns:
        raise ValueError(f"{index_path} has no '{label_col}' column (task '{task}' unsupported).")
    df = df.dropna(subset=[label_col])
    paths = df['path'].astype(str)
    # Relative paths in index.csv are relative to the dataset directory.
    paths = paths.where(paths.map(os.path.isabs), paths.map(lambda p: os.path.join(data_dir, p)))
    out = pd.DataFrame({
        'path': paths.values,
        'label': df[label_col].astype(int).values,
        'patient_id': df['patient_id'].astype(str).values,
    })
    return out.reset_index(drop=True)


def cap_samples(df: pd.DataFrame, max_samples: Optional[int], seed: int) -> pd.DataFrame:
    """Label-stratified random cap for very large patch datasets."""
    if not max_samples or len(df) <= max_samples:
        return df
    frac = max_samples / len(df)
    parts = []
    for label in sorted(df['label'].unique()):
        g = df[df['label'] == label]
        parts.append(g.sample(n=max(1, int(round(len(g) * frac))), random_state=seed))
    capped = pd.concat(parts)
    print(f"  Capped {len(df):,} -> {len(capped):,} samples (label-stratified, seed={seed})")
    return capped.reset_index(drop=True)
