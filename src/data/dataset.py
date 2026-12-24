import os
import random
import numpy as np
import torch
from torch.utils.data import Dataset, DataLoader
from torchvision import transforms
from PIL import Image
from sklearn.model_selection import GroupShuffleSplit, GroupKFold, train_test_split
try:
    from sklearn.model_selection import StratifiedGroupKFold
except ImportError:
    StratifiedGroupKFold = None
import pandas as pd
from typing import Optional, Tuple, Dict

from .registry import (
    DATASET_SPECS,
    SUPPORTED_DATASETS,
    default_data_dir,
    get_class_names,
    load_index_table,
    cap_samples,
)


def set_seed(seed=42, deterministic: bool = False):
    """Seed every RNG.

    BUGFIX: this used to force cudnn.deterministic=True / benchmark=False on
    every call, silently overriding the `gpu.benchmark_mode` setting from the
    config (and slowing every model down). Determinism is now opt-in.
    """
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    if deterministic:
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False


def compute_class_weights(labels, num_classes):
    """
    Compute inverse-frequency class weights for handling imbalanced subtypes.

    Returns a FloatTensor of shape (num_classes,) suitable for
    nn.CrossEntropyLoss(weight=...).
    """
    counts = np.bincount(np.asarray(labels, dtype=int), minlength=num_classes).astype(float)
    # Avoid division by zero for missing classes
    counts = np.where(counts == 0, 1.0, counts)
    weights = 1.0 / counts
    # Normalize so weights sum to num_classes (keeps loss scale comparable)
    weights = weights / weights.sum() * num_classes
    return torch.FloatTensor(weights)


DATASET_NAMES = {k: v['title'] for k, v in DATASET_SPECS.items()}


class BreakHisDataset(Dataset):
    """
    Generic (path, label) image dataset. Used for BreakHis and every other
    image dataset in the registry. Images are converted to RGB, so grayscale
    ultrasound / mammography images work with ImageNet-pretrained backbones.
    """
    def __init__(self, df_paths, df_labels, transform=None, patient_ids=None):
        self.paths = pd.Series(df_paths).reset_index(drop=True)
        self.labels = pd.Series(df_labels).reset_index(drop=True).astype(int)
        # Optional: used for patient-level test metrics (not needed for training).
        self.patient_ids = (pd.Series(patient_ids).reset_index(drop=True).astype(str)
                            if patient_ids is not None else None)
        self.transform = transform

    def __len__(self):
        return len(self.paths)

    def __getitem__(self, idx):
        # A single unreadable file must not kill a multi-day unattended run, but
        # if MANY files are missing (wrong data_dir / stale index) fail loudly
        # instead of recursing until RecursionError.
        for attempt in range(min(20, len(self))):
            j = (idx + attempt) % len(self)
            img_path = self.paths.iloc[j]
            try:
                image = Image.open(img_path).convert('RGB')
                label = self.labels.iloc[j]
                break
            except Exception as e:
                print(f"WARNING: could not load {img_path}: {e} -- substituting another sample")
        else:
            raise RuntimeError(
                f"20 consecutive images could not be read (last: {img_path}). The dataset index is "
                f"stale or data_dir is wrong -- re-run scripts/prepare_datasets.py for this dataset.")

        if self.transform:
            image = self.transform(image)

        return image, int(label)


ImageTableDataset = BreakHisDataset


def get_transforms():
    """Returns train and validation/test transforms.

    Train augmentations are designed for histopathology:
      - Flips/rotations: staining orientation is irrelevant
      - ColorJitter: handles stain variation across slides
      - RandomAffine: mimics slight tissue section misalignments
      - RandomErasing: cutout-style regularization for occlusion robustness
    """
    train_transform = transforms.Compose([
        transforms.Resize((224, 224)),
        transforms.RandomHorizontalFlip(),
        transforms.RandomVerticalFlip(),
        transforms.RandomRotation(20),
        transforms.RandomAffine(degrees=0, translate=(0.05, 0.05), scale=(0.95, 1.05)),
        transforms.ColorJitter(brightness=0.15, contrast=0.15, saturation=0.1, hue=0.05),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406],
                             std=[0.229, 0.224, 0.225]),
        transforms.RandomErasing(p=0.1, scale=(0.02, 0.1), ratio=(0.3, 3.3)),
    ])

    val_test_transform = transforms.Compose([
        transforms.Resize((224, 224)),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406],
                             std=[0.229, 0.224, 0.225])
    ])

    return train_transform, val_test_transform


def make_loader(dataset, batch_size, shuffle, num_workers, drop_last=False):
    """DataLoader with sensible defaults for long GPU runs.

    drop_last is used for training so a trailing batch of size 1 can never
    crash BatchNorm layers ("Expected more than 1 value per channel").
    """
    return DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=shuffle,
        num_workers=num_workers,
        pin_memory=torch.cuda.is_available(),
        drop_last=drop_last and len(dataset) > batch_size,
        persistent_workers=num_workers > 0,
    )

def _build_group_label_table(df: pd.DataFrame) -> pd.DataFrame:
    """
    Build a patient-level label table for stratified group splits.

    If a patient appears with mixed labels, use the majority label.
    """
    group_df = (
        df.groupby('patient_id')['label']
        .agg(lambda x: x.value_counts().idxmax())
        .reset_index()
    )
    return group_df


def stratified_group_holdout_split(
    df: pd.DataFrame,
    test_size: float,
    seed: int,
) -> Tuple[np.ndarray, np.ndarray]:
    """
    Create a patient-grouped, class-stratified holdout split.
    """
    group_df = _build_group_label_table(df)

    try:
        train_groups, test_groups = train_test_split(
            group_df['patient_id'].values,
            test_size=test_size,
            random_state=seed,
            stratify=group_df['label'].values,
        )
    except ValueError as exc:
        # Too few patients in some class to stratify (tiny subsets / rare subtypes).
        print(f"  ⚠ Stratified holdout impossible ({exc}); using unstratified grouped split.")
        train_groups, test_groups = train_test_split(
            group_df['patient_id'].values,
            test_size=test_size,
            random_state=seed,
        )

    train_mask = df['patient_id'].isin(set(train_groups))
    test_mask = df['patient_id'].isin(set(test_groups))

    train_idx = np.where(train_mask)[0]
    test_idx = np.where(test_mask)[0]
    return train_idx, test_idx

# ─────────────────────────────────────────────
# BreakHis 8-Class Subtype Mapping
# ─────────────────────────────────────────────
# Maps folder name substrings → integer label (0-7)
# Source: BreakHis directory structure:
#   benign/SOB/{adenosis, fibroadenoma, phyllodes_tumor, tubular_adenoma}
#   malignant/SOB/{ductal_carcinoma, lobular_carcinoma, mucinous_carcinoma, papillary_carcinoma}

BREAKHIS_8CLASS_MAP = {
    # Benign subtypes (labels 0-3)
    'adenosis':          0,
    'fibroadenoma':      1,
    'phyllodes_tumor':   2,
    'tubular_adenoma':   3,
    # Malignant subtypes (labels 4-7)
    'ductal_carcinoma':  4,
    'lobular_carcinoma': 5,
    'mucinous_carcinoma': 6,
    'papillary_carcinoma': 7,
}

BREAKHIS_8CLASS_NAMES = [
    'Adenosis',          # 0 — Benign
    'Fibroadenoma',      # 1 — Benign
    'Phyllodes',         # 2 — Benign
    'Tubular_Adenoma',   # 3 — Benign
    'Ductal_Carcinoma',  # 4 — Malignant
    'Lobular_Carcinoma', # 5 — Malignant
    'Mucinous_Carcinoma',# 6 — Malignant
    'Papillary_Carcinoma',# 7 — Malignant
]


def _infer_8class_label_from_path(path_str: str) -> int:
    """
    Infer the 8-class BreakHis subtype label from the directory path.

    Uses the subfolder name (e.g. 'ductal_carcinoma') which is far more
    reliable than filename acronym matching, since the folder names are
    standardized in the official BreakHis release.

    Returns integer label 0-7, or -1 if subtype cannot be determined.
    """
    norm = path_str.replace("\\", "/").lower()
    for folder_key, label in BREAKHIS_8CLASS_MAP.items():
        if f"/{folder_key}/" in norm:
            return label
    return -1


def parse_breakhis_directory(data_dir, task="binary"):
    """
    Walks the BreakHis directory and extracts paths, labels, and patient IDs.

    Args:
        data_dir: Root of the BreaKHis_v1 dataset.
        task: "binary" (Benign=0 vs Malignant=1) or
              "multi"  (8-class subtype, labels 0-7 per BREAKHIS_8CLASS_MAP).

    Returns:
        pd.DataFrame with columns ['path', 'label', 'patient_id'].
    """
    paths = []
    labels = []
    patient_ids = []

    for root, _, files in os.walk(data_dir):
        for file in files:
            if not file.lower().endswith('.png'):
                continue

            full_path = os.path.join(root, file)
            norm_path = full_path.replace("\\", "/").lower()

            # ── Binary label from path ──────────────────────────────────
            if 'benign' in norm_path:
                binary_label = 0
            elif 'malignant' in norm_path:
                binary_label = 1
            else:
                continue  # Cannot determine class — skip

            # ── Extract patient ID from filename ─────────────────────────
            # Standard BreakHis filename format:
            #   SOB_M_DC_14-9461_100X_00001.png  →  patient_id = '14-9461'
            try:
                patient_id = file.split('_')[3]
            except IndexError:
                # Fallback: use the patient-folder name (2 levels up from magnification)
                patient_id = os.path.basename(
                    os.path.dirname(os.path.dirname(full_path))
                )

            if task == "binary":
                paths.append(full_path)
                labels.append(binary_label)
                patient_ids.append(patient_id)

            elif task == "multi":
                # ── 8-class label from folder structure ─────────────────
                multi_label = _infer_8class_label_from_path(full_path)
                if multi_label == -1:
                    continue  # Subtype folder not recognized — skip
                paths.append(full_path)
                labels.append(multi_label)
                patient_ids.append(patient_id)

    df = pd.DataFrame({
        'path': paths,
        'label': labels,
        'patient_id': patient_ids,
    })

    if len(df) == 0:
        raise ValueError(
            f"No images found in '{data_dir}' for task='{task}'. "
            "Check that data_dir points to the BreaKHis_v1 root and that "
            "the folder structure matches the standard BreakHis layout."
        )

    return df

def get_dataloaders(data_dir, task="binary", batch_size=32, subset_size=None, num_workers=4):
    """
    Creates DataLoaders with Grouped Stratification by Patient ID (70/15/15 split).
    """
    df = parse_breakhis_directory(data_dir, task)
    
    if len(df) == 0:
        raise ValueError(f"No images found in {data_dir} for task {task}.")
    
    if subset_size:
        # Take a subset but try to keep it patient-grouped if possible
        # We sample randomly so we get a mix of classes, which is crucial for
        # ROC AUC scoring not to crash due to single-class batches.
        df = df.sample(n=min(subset_size, len(df)), random_state=42).reset_index(drop=True)
        print(f"Using random subset of size: {len(df)}")
        
    print(f"Total images found: {len(df)} | Task: {task}")
    print(df['label'].value_counts())
        
    # Split 1: 70% Train, 30% Temp (Val + Test), patient-grouped and stratified
    train_idx, temp_idx = stratified_group_holdout_split(df, test_size=0.30, seed=42)
    
    df_train = df.iloc[train_idx].reset_index(drop=True)
    df_temp = df.iloc[temp_idx].reset_index(drop=True)
    
    # Split 2: 50% Val, 50% Test from the Temp partition (resulting in 15% / 15% overall)
    val_idx, test_idx = stratified_group_holdout_split(df_temp, test_size=0.50, seed=42)
    
    df_val = df_temp.iloc[val_idx].reset_index(drop=True)
    df_test = df_temp.iloc[test_idx].reset_index(drop=True)
    
    # Assertions to ensure NO data leakage (No overlapping patients)
    train_patients = set(df_train['patient_id'])
    val_patients = set(df_val['patient_id'])
    test_patients = set(df_test['patient_id'])
    
    assert len(train_patients.intersection(val_patients)) == 0, "Leakage: Train and Val share patients!"
    assert len(train_patients.intersection(test_patients)) == 0, "Leakage: Train and Test share patients!"
    assert len(val_patients.intersection(test_patients)) == 0, "Leakage: Val and Test share patients!"

    print(f"Split completed. Train: {len(df_train)} | Val: {len(df_val)} | Test: {len(df_test)}")
    
    train_tf, val_tf = get_transforms()
    
    train_ds = BreakHisDataset(df_train['path'], df_train['label'], transform=train_tf)
    val_ds = BreakHisDataset(df_val['path'], df_val['label'], transform=val_tf)
    test_ds = BreakHisDataset(df_test['path'], df_test['label'], transform=val_tf)
    
    train_loader = DataLoader(train_ds, batch_size=batch_size, shuffle=True, num_workers=num_workers, pin_memory=True)
    val_loader = DataLoader(val_ds, batch_size=batch_size, shuffle=False, num_workers=num_workers, pin_memory=True)
    test_loader = DataLoader(test_ds, batch_size=batch_size, shuffle=False, num_workers=num_workers, pin_memory=True)
    
    return train_loader, val_loader, test_loader, len(df['label'].unique())



def grouped_kfold_from_dataframe(df, n_folds=5, batch_size=32, num_workers=4, seed=42,
                                 test_size=0.15):
    """
    Generator that yields (fold_idx, train_loader, val_loader, test_loader, num_classes)
    for a table with columns ['path', 'label', 'patient_id'].

    - A fixed, patient-grouped, label-stratified test set (test_size) is held out
      BEFORE folding and is identical for every fold and every model.
    - The remaining pool is split with StratifiedGroupKFold, so no patient ever
      appears in both train and validation.
    """
    set_seed(seed)
    num_classes = len(df['label'].unique())
    print(f"Total images: {len(df)} | Classes present: {num_classes} | Patients: {df['patient_id'].nunique()}")
    print(df['label'].value_counts().sort_index().to_dict())

    # ── Hold out a fixed test set (patient-grouped + stratified) ──
    trainval_idx, test_idx = stratified_group_holdout_split(df, test_size=test_size, seed=seed)

    df_trainval = df.iloc[trainval_idx].reset_index(drop=True)
    df_test = df.iloc[test_idx].reset_index(drop=True)

    tv_patients = set(df_trainval['patient_id'])
    test_patients = set(df_test['patient_id'])
    assert len(tv_patients & test_patients) == 0, "Leakage: TrainVal and Test share patients!"

    print(f"Held-out test set: {len(df_test)} images ({len(test_patients)} patients)")
    print(f"Train+Val pool: {len(df_trainval)} images — splitting into {n_folds} folds\n")

    train_tf, val_tf = get_transforms()
    test_ds = BreakHisDataset(df_test['path'], df_test['label'], transform=val_tf,
                              patient_ids=df_test['patient_id'])
    test_loader = make_loader(test_ds, batch_size, shuffle=False, num_workers=num_workers)

    overall_ratio = df_trainval['label'].value_counts(normalize=True).sort_index()
    MAX_RATIO_DEVIATION = 0.15
    MAX_RESHUFFLE_ATTEMPTS = 5

    def _get_split_iter(splitter_seed):
        if StratifiedGroupKFold is not None:
            sp = StratifiedGroupKFold(n_splits=n_folds, shuffle=True, random_state=splitter_seed)
        else:
            print("Warning: StratifiedGroupKFold not available; falling back to GroupKFold.")
            sp = GroupKFold(n_splits=n_folds)
        return list(sp.split(df_trainval, df_trainval['label'], groups=df_trainval['patient_id']))

    def _check_fold_balance(split_list):
        for _, val_idx in split_list:
            fold_ratio = df_trainval.iloc[val_idx]['label'].value_counts(normalize=True).sort_index()
            if len(fold_ratio) < len(overall_ratio):
                return False
            for cls in overall_ratio.index:
                if abs(fold_ratio.get(cls, 0.0) - overall_ratio[cls]) > MAX_RATIO_DEVIATION:
                    return False
        return True

    current_seed = seed
    splits = _get_split_iter(current_seed)
    for attempt in range(MAX_RESHUFFLE_ATTEMPTS):
        if _check_fold_balance(splits):
            break
        current_seed = current_seed + attempt + 1
        print(f"  ⚠ Fold balance check failed (attempt {attempt + 1}), reshuffling with seed={current_seed}...")
        splits = _get_split_iter(current_seed)
    else:
        print("  ⚠ Could not achieve balanced folds after max attempts — using best available split.")

    for fold_idx, (train_idx, val_idx) in enumerate(splits):
        df_train = df_trainval.iloc[train_idx].reset_index(drop=True)
        df_val = df_trainval.iloc[val_idx].reset_index(drop=True)

        assert len(set(df_train['patient_id']) & set(df_val['patient_id'])) == 0, f"Leakage in fold {fold_idx}!"

        print(f"Fold {fold_idx + 1}/{n_folds} — Train: {len(df_train)} | Val: {len(df_val)}")
        print(f"  Train labels: {df_train['label'].value_counts().sort_index().to_dict()}")
        print(f"  Val labels:   {df_val['label'].value_counts().sort_index().to_dict()}")

        train_ds = BreakHisDataset(df_train['path'], df_train['label'], transform=train_tf)
        val_ds = BreakHisDataset(df_val['path'], df_val['label'], transform=val_tf)

        train_loader = make_loader(train_ds, batch_size, shuffle=True, num_workers=num_workers, drop_last=True)
        val_loader = make_loader(val_ds, batch_size, shuffle=False, num_workers=num_workers)

        yield fold_idx, train_loader, val_loader, test_loader, num_classes


def get_kfold_splits(data_dir, task="binary", n_folds=5, batch_size=32,
                     subset_size=None, num_workers=4, seed=42):
    """
    BreakHis K-fold generator (patient-grouped). Yields
    (fold_idx, train_loader, val_loader, test_loader, num_classes).
    """
    set_seed(seed)
    df = parse_breakhis_directory(data_dir, task)
    if subset_size:
        df = df.sample(n=min(subset_size, len(df)), random_state=seed).reset_index(drop=True)
        print(f"Using random subset of size: {len(df)}")
    print(f"BreakHis | Task: {task}")
    yield from grouped_kfold_from_dataframe(df, n_folds, batch_size, num_workers, seed)


# ─────────────────────────────────────────────
# Wisconsin Breast Cancer Dataset (WBCD) Loader
# ─────────────────────────────────────────────

class WBCDDataset(Dataset):
    """
    Dataset loader for Wisconsin Breast Cancer Dataset (WBCD).
    
    WBCD contains features computed from digitized images of fine needle aspirates
    of breast masses, with labels for benign and malignant cases.
    
    Features (10 real-valued):
    - radius, texture, perimeter, area, smoothness
    - compactness, concavity, concave points, symmetry, fractal dimension
    
    Label: 0 = benign, 1 = malignant
    """
    
    def __init__(
        self,
        data_path: str,
        transform: Optional[transforms.Compose] = None,
        subset_size: Optional[int] = None,
        seed: int = 42,
    ):
        self.data_path = data_path
        self.transform = transform
        
        # Load data
        df = self._load_wbcd(data_path)
        
        if subset_size is not None:
            df = df.sample(n=min(subset_size, len(df)), random_state=seed)
        
        self.data = df.drop('label', axis=1).values.astype(np.float32)
        self.labels = df['label'].values.astype(np.int64)
    
    def _load_wbcd(self, data_path: str) -> pd.DataFrame:
        """Load WBCD dataset from CSV."""
        df = pd.read_csv(data_path)
        
        # Handle different column naming conventions
        if 'diagnosis' in df.columns:
            # Map diagnosis to binary label
            df['label'] = (df['diagnosis'] == 'M').astype(int)
            df = df.drop('diagnosis', axis=1)
        elif 'Label' in df.columns:
            df = df.rename(columns={'Label': 'label'})
        
        # Drop ID column if present
        if 'id' in df.columns or 'ID' in df.columns:
            df = df.drop(columns=[c for c in df.columns if c.lower() == 'id'], axis=1)
        
        return df
    
    def __len__(self) -> int:
        return len(self.data)
    
    def __getitem__(self, idx: int) -> Tuple[torch.Tensor, int]:
        sample = self.data[idx].copy()
        label = self.labels[idx]
        
        # Convert to image-like format for model compatibility
        # Reshape to (1, 10, 1) and apply transform if any
        sample = sample.reshape(1, -1, 1)
        
        if self.transform:
            # For tabular data, we skip image transforms
            pass
        
        sample = torch.from_numpy(sample).float()
        # Flatten for fully connected layers
        sample = sample.view(-1)
        
        return sample, label


def get_wbcd_dataloaders(
    data_path: str,
    batch_size: int = 32,
    subset_size: Optional[int] = None,
    num_workers: int = 4,
    seed: int = 42,
    val_split: float = 0.15,
    test_split: float = 0.15,
) -> Tuple[DataLoader, DataLoader, DataLoader, int]:
    """
    Create DataLoaders for WBCD dataset.
    
    Args:
        data_path: Path to WBCD CSV file.
        batch_size: Batch size.
        subset_size: Optional subset size for testing.
        num_workers: DataLoader workers.
        seed: Random seed.
        val_split: Validation split ratio.
        test_split: Test split ratio.
    
    Returns:
        (train_loader, val_loader, test_loader, num_classes)
    """
    set_seed(seed)
    
    # Load full dataset
    df = pd.read_csv(data_path)
    
    if 'diagnosis' in df.columns:
        df['label'] = (df['diagnosis'] == 'M').astype(int)
        df = df.drop('diagnosis', axis=1)
    
    # Drop ID if present
    id_cols = [c for c in df.columns if c.lower() == 'id']
    if id_cols:
        df = df.drop(columns=id_cols)
    
    if subset_size:
        df = df.sample(n=min(subset_size, len(df)), random_state=seed)
    
    # Split data
    from sklearn.model_selection import train_test_split
    
    X = df.drop('label', axis=1).values
    y = df['label'].values
    
    # First split: train+val vs test
    X_trainval, X_test, y_trainval, y_test = train_test_split(
        X, y, test_size=test_split, random_state=seed, stratify=y
    )
    
    # Second split: train vs val
    X_train, X_val, y_train, y_val = train_test_split(
        X_trainval, y_trainval, test_size=val_split/(1-test_split), 
        random_state=seed, stratify=y_trainval
    )
    
    # Create simple tensor datasets
    from torch.utils.data import TensorDataset
    
    train_ds = TensorDataset(
        torch.from_numpy(X_train).float(),
        torch.from_numpy(y_train).long()
    )
    val_ds = TensorDataset(
        torch.from_numpy(X_val).float(),
        torch.from_numpy(y_val).long()
    )
    test_ds = TensorDataset(
        torch.from_numpy(X_test).float(),
        torch.from_numpy(y_test).long()
    )
    
    train_loader = DataLoader(
        train_ds, batch_size=batch_size, shuffle=True,
        num_workers=num_workers, pin_memory=True
    )
    val_loader = DataLoader(
        val_ds, batch_size=batch_size, shuffle=False,
        num_workers=num_workers, pin_memory=True
    )
    test_loader = DataLoader(
        test_ds, batch_size=batch_size, shuffle=False,
        num_workers=num_workers, pin_memory=True
    )
    
    return train_loader, val_loader, test_loader, 2


# ─────────────────────────────────────────────
# SEER Breast Cancer Dataset Loader
# ─────────────────────────────────────────────

class SEERDataset(Dataset):
    """
    Dataset loader for SEER Breast Cancer Dataset.

    SEER (Surveillance, Epidemiology, and End Results Program) contains
    cancer incidence and survival data from multiple registries.

    Typical features:
    - Age at diagnosis
    - Race/ethnicity
    - Tumor size, grade, stage
    - Survival time, vital status

    This loader expects preprocessed SEER data in CSV format.
    """

    def __init__(
        self,
        data_path: str,
        transform: Optional[transforms.Compose] = None,
        subset_size: Optional[int] = None,
        seed: int = 42,
        target_column: str = 'VitalStatusRecoded',
    ):
        self.data_path = data_path
        self.transform = transform
        self.target_column = target_column

        # Load data
        df = self._load_seer(data_path, target_column)

        if subset_size is not None:
            df = df.sample(n=min(subset_size, len(df)), random_state=seed)

        # Separate features and labels
        feature_cols = [c for c in df.columns if c != 'label']
        self.data = df[feature_cols].values.astype(np.float32)
        self.labels = df['label'].values.astype(np.int64)

    def _load_seer(self, data_path: str, target_column: str) -> pd.DataFrame:
        """Load and preprocess SEER dataset."""
        df = pd.read_csv(data_path)

        # Map target to binary label if needed
        if target_column in df.columns:
            if df[target_column].dtype == 'object':
                # Binary classification: Alive vs Deceased
                df['label'] = (df[target_column] == 'Alive').astype(int)
            else:
                df['label'] = df[target_column]
            df = df.drop(target_column, axis=1)
        elif 'label' not in df.columns:
            raise ValueError(f"Target column '{target_column}' not found in data")

        # Handle missing values
        df = df.fillna(df.median(numeric_only=True))

        # Drop rows with remaining NaN
        df = df.dropna()

        return df

    def __len__(self) -> int:
        return len(self.data)

    def __getitem__(self, idx: int) -> Tuple[torch.Tensor, int]:
        sample = self.data[idx].copy()
        label = self.labels[idx]

        sample = torch.from_numpy(sample).float()
        return sample, label


def get_seer_dataloaders(
    data_path: str,
    batch_size: int = 32,
    subset_size: Optional[int] = None,
    num_workers: int = 4,
    seed: int = 42,
    val_split: float = 0.15,
    test_split: float = 0.15,
    target_column: str = 'VitalStatusRecoded',
) -> Tuple[DataLoader, DataLoader, DataLoader, int]:
    """
    Create DataLoaders for SEER dataset.

    Args:
        data_path: Path to SEER CSV file.
        batch_size: Batch size.
        subset_size: Optional subset size.
        num_workers: DataLoader workers.
        seed: Random seed.
        val_split: Validation split.
        test_split: Test split.
        target_column: Target column for prediction.

    Returns:
        (train_loader, val_loader, test_loader, num_classes)
    """
    set_seed(seed)

    df = pd.read_csv(data_path)

    # Map target
    if target_column in df.columns:
        if df[target_column].dtype == 'object':
            df['label'] = (df[target_column] == 'Alive').astype(int)
        else:
            df['label'] = df[target_column]
        df = df.drop(target_column, axis=1)

    # Handle missing values
    df = df.fillna(df.median(numeric_only=True))
    df = df.dropna()

    if subset_size:
        df = df.sample(n=min(subset_size, len(df)), random_state=seed)

    # Split
    from sklearn.model_selection import train_test_split

    X = df.drop('label', axis=1).values
    y = df['label'].values

    X_trainval, X_test, y_trainval, y_test = train_test_split(
        X, y, test_size=test_split, random_state=seed, stratify=y if len(np.unique(y)) > 1 else None
    )

    if len(np.unique(y_trainval)) > 1:
        X_train, X_val, y_train, y_val = train_test_split(
            X_trainval, y_trainval, test_size=val_split/(1-test_split),
            random_state=seed, stratify=y_trainval
        )
    else:
        X_train, X_val, y_train, y_val = train_test_split(
            X_trainval, y_trainval, test_size=val_split/(1-test_split),
            random_state=seed
        )

    from torch.utils.data import TensorDataset

    train_ds = TensorDataset(torch.from_numpy(X_train).float(), torch.from_numpy(y_train).long())
    val_ds = TensorDataset(torch.from_numpy(X_val).float(), torch.from_numpy(y_val).long())
    test_ds = TensorDataset(torch.from_numpy(X_test).float(), torch.from_numpy(y_test).long())

    train_loader = DataLoader(train_ds, batch_size=batch_size, shuffle=True, num_workers=num_workers, pin_memory=True)
    val_loader = DataLoader(val_ds, batch_size=batch_size, shuffle=False, num_workers=num_workers, pin_memory=True)
    test_loader = DataLoader(test_ds, batch_size=batch_size, shuffle=False, num_workers=num_workers, pin_memory=True)

    return train_loader, val_loader, test_loader, 2



# ─────────────────────────────────────────────
# Unified Multi-Dataset Loader (image datasets)
# ─────────────────────────────────────────────

def load_dataset_table(dataset_name: str, data_dir: Optional[str], task: str = 'binary',
                       subset_size: Optional[int] = None, seed: int = 42) -> pd.DataFrame:
    """Return the ['path', 'label', 'patient_id'] table for any registered dataset."""
    if dataset_name not in DATASET_SPECS:
        raise ValueError(f"Unknown dataset '{dataset_name}'. Supported: {SUPPORTED_DATASETS}")
    get_class_names(dataset_name, task)  # validates the task
    data_dir = data_dir or default_data_dir(dataset_name)

    if dataset_name == 'breakhis':
        df = parse_breakhis_directory(data_dir, task)
    else:
        df = load_index_table(dataset_name, data_dir, task)
        df = cap_samples(df, DATASET_SPECS[dataset_name].get('max_samples'), seed)

    if subset_size:
        df = df.sample(n=min(subset_size, len(df)), random_state=seed).reset_index(drop=True)
        print(f"Using random subset of size: {len(df)}")
    return df


def get_multidataset_kfold_splits(
    dataset_name: str,
    data_dir: Optional[str],
    task: str = 'binary',
    n_folds: int = 5,
    batch_size: int = 32,
    subset_size: Optional[int] = None,
    num_workers: int = 4,
    seed: int = 42,
):
    """
    Unified, patient-grouped k-fold CV for every registered image dataset
    (breakhis, busi, busbra, cbis_ddsm, idc, bach, pcam).

    Yields:
        (fold_idx, train_loader, val_loader, test_loader, num_classes)
    """
    print(f"\nDataset: {DATASET_NAMES.get(dataset_name, dataset_name)} | task={task}")
    df = load_dataset_table(dataset_name, data_dir, task, subset_size, seed)
    yield from grouped_kfold_from_dataframe(df, n_folds, batch_size, num_workers, seed)
