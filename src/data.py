"""Loading and preprocessing for the NSL-KDD dataset.

The original notebook encoded labels with ``pd.factorize`` applied separately to
the train and test frames. Since factorize numbers categories in order of first
appearance, the same integer denoted different attacks in each split, and the
model was graded against labels it had never learned. That inconsistency alone
accounts for the collapse in test accuracy. Here labels are encoded once,
mapping every attack name onto a fixed set of five categories with a stable
integer ordering, so a class index means the same thing in every split.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd
import torch
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler

# NSL-KDD ships as headerless CSV; these are the 41 features plus the label
# and the difficulty level (which we discard).
COLUMNS = [
    "duration", "protocol_type", "service", "flag", "src_bytes", "dst_bytes",
    "land", "wrong_fragment", "urgent", "hot", "num_failed_logins", "logged_in",
    "num_compromised", "root_shell", "su_attempted", "num_root",
    "num_file_creations", "num_shells", "num_access_files", "num_outbound_cmds",
    "is_host_login", "is_guest_login", "count", "srv_count", "serror_rate",
    "srv_serror_rate", "rerror_rate", "srv_rerror_rate", "same_srv_rate",
    "diff_srv_rate", "srv_diff_host_rate", "dst_host_count", "dst_host_srv_count",
    "dst_host_same_srv_rate", "dst_host_diff_srv_rate",
    "dst_host_same_src_port_rate", "dst_host_srv_diff_host_rate",
    "dst_host_serror_rate", "dst_host_srv_serror_rate", "dst_host_rerror_rate",
    "dst_host_srv_rerror_rate", "attack", "level",
]

CATEGORICAL_COLS = ["protocol_type", "service", "flag"]

# Byte and connection-count columns span several orders of magnitude, so a
# log1p transform (which leaves zeros at zero) keeps the standardizer from being
# dominated by a handful of large flows.
LOG_COLS = ["src_bytes", "dst_bytes", "duration", "count", "srv_count",
            "dst_host_count", "dst_host_srv_count"]

# The canonical NSL-KDD taxonomy folds every attack name into one of five
# categories. The ordering below is fixed so the integer codes are identical
# whichever split, or subset of names, we happen to encode.
CLASS_NAMES = ["normal", "dos", "probe", "r2l", "u2r"]
CLASS_TO_IDX = {name: i for i, name in enumerate(CLASS_NAMES)}

ATTACK_TO_CATEGORY = {
    "normal": "normal",
    # Denial of service
    "back": "dos", "land": "dos", "neptune": "dos", "pod": "dos",
    "smurf": "dos", "teardrop": "dos", "apache2": "dos", "udpstorm": "dos",
    "processtable": "dos", "worm": "dos", "mailbomb": "dos",
    # Probing / surveillance
    "satan": "probe", "ipsweep": "probe", "nmap": "probe", "portsweep": "probe",
    "mscan": "probe", "saint": "probe",
    # Remote to local
    "guess_passwd": "r2l", "ftp_write": "r2l", "imap": "r2l", "phf": "r2l",
    "multihop": "r2l", "warezmaster": "r2l", "warezclient": "r2l", "spy": "r2l",
    "xlock": "r2l", "xsnoop": "r2l", "snmpguess": "r2l", "snmpgetattack": "r2l",
    "httptunnel": "r2l", "sendmail": "r2l", "named": "r2l",
    # User to root
    "buffer_overflow": "u2r", "loadmodule": "u2r", "rootkit": "u2r",
    "perl": "u2r", "sqlattack": "u2r", "xterm": "u2r", "ps": "u2r",
}


def _encode_labels(attack: pd.Series, task: str) -> np.ndarray:
    """Map raw attack names to their fixed integer codes.

    Any name outside the taxonomy is treated as a hard error rather than
    silently dropped, since a missing mapping would quietly corrupt the labels.
    """
    unknown = set(attack.unique()) - set(ATTACK_TO_CATEGORY)
    if unknown:
        raise ValueError(f"Unmapped attack names: {sorted(unknown)}")
    cat = attack.map(ATTACK_TO_CATEGORY)
    if task == "binary":
        codes = (cat != "normal").astype(np.int64).to_numpy()
    else:
        codes = cat.map(CLASS_TO_IDX).astype(np.int64).to_numpy()
    # torch.from_numpy shares memory and rejects a read-only view, so hand it a
    # fresh contiguous array.
    return np.ascontiguousarray(codes)


@dataclass
class Dataset:
    """A prepared split. The ``df_*`` frames retain the raw feature columns
    (protocol_type, byte counts, and so on) that the hypergraph builders read
    directly, alongside the standardized tensors the models consume."""
    X_train: torch.Tensor
    y_train: torch.Tensor
    X_val: torch.Tensor
    y_val: torch.Tensor
    X_test: torch.Tensor
    y_test: torch.Tensor
    df_train: pd.DataFrame
    df_val: pd.DataFrame
    df_test: pd.DataFrame
    feature_names: list[str]
    class_names: list[str]

    @property
    def num_features(self) -> int:
        return self.X_train.shape[1]

    @property
    def num_classes(self) -> int:
        return len(self.class_names)


def _read(path: str) -> pd.DataFrame:
    df = pd.read_csv(path, header=None, names=COLUMNS)
    return df.drop(columns=["level"])


def _preprocess_features(
    df_train: pd.DataFrame, *others: pd.DataFrame
) -> tuple[np.ndarray, ...]:
    """One-hot encode the categoricals, compress the heavy-tailed columns, drop
    constant features, and standardize. The scaler, the column layout, and the
    set of retained columns are all determined from the training frame and then
    applied unchanged to the others, so no test statistics leak backwards."""
    frames = [df_train, *others]
    feats = [f.drop(columns=["attack"]).copy() for f in frames]

    for f in feats:
        for col in LOG_COLS:
            f[col] = np.log1p(f[col].clip(lower=0))

    # One-hot the categoricals, then reindex every split onto the training
    # columns so that services present only in test do not shift the layout.
    feats = [pd.get_dummies(f, columns=CATEGORICAL_COLS) for f in feats]
    train_cols = feats[0].columns
    feats = [f.reindex(columns=train_cols, fill_value=0) for f in feats]

    # num_outbound_cmds is identically zero throughout NSL-KDD; columns like it
    # contribute nothing and leave the scaler dividing by a zero variance.
    nonconstant = feats[0].nunique() > 1
    keep_cols = train_cols[nonconstant.to_numpy()]
    feats = [f[keep_cols] for f in feats]

    scaler = StandardScaler()
    out = [scaler.fit_transform(feats[0].to_numpy(dtype=np.float64))]
    for f in feats[1:]:
        out.append(scaler.transform(f.to_numpy(dtype=np.float64)))
    return (*[o.astype(np.float32) for o in out], list(keep_cols))


def load_dataset(
    data_dir: str = "data",
    protocol: str = "official",
    task: str = "multiclass",
    val_size: float = 0.15,
    seed: int = 42,
) -> Dataset:
    """Assemble NSL-KDD into a :class:`Dataset`.

    The ``protocol`` argument selects the evaluation regime. Under ``"official"``
    the train and validation folds are carved from KDDTrain+ and the test fold
    is KDDTest+ as distributed; this is the demanding benchmark, since KDDTest+
    deliberately introduces attack types absent from training. Under
    ``"merged"`` the two files are concatenated and split by stratified sampling,
    which removes that distribution shift and reports the substantially higher
    numbers one should quote only alongside the caveat.

    ``task`` is either ``"multiclass"`` over the five categories or ``"binary"``
    (normal against everything else).
    """
    train_path = f"{data_dir}/KDDTrain+.txt"
    test_path = f"{data_dir}/KDDTest+.txt"

    if protocol == "official":
        full_train = _read(train_path).reset_index(drop=True)
        df_test = _read(test_path).reset_index(drop=True)
        y_full = _encode_labels(full_train["attack"], task)
        tr_idx, val_idx = train_test_split(
            np.arange(len(full_train)), test_size=val_size,
            random_state=seed, stratify=y_full,
        )
        df_train = full_train.iloc[tr_idx].reset_index(drop=True)
        df_val = full_train.iloc[val_idx].reset_index(drop=True)
    elif protocol == "merged":
        merged = pd.concat([_read(train_path), _read(test_path)],
                           ignore_index=True)
        y_all = _encode_labels(merged["attack"], task)
        idx = np.arange(len(merged))
        trainval_idx, test_idx = train_test_split(
            idx, test_size=0.2, random_state=seed, stratify=y_all)
        tr_idx, val_idx = train_test_split(
            trainval_idx, test_size=val_size, random_state=seed,
            stratify=y_all[trainval_idx])
        df_train = merged.iloc[tr_idx].reset_index(drop=True)
        df_val = merged.iloc[val_idx].reset_index(drop=True)
        df_test = merged.iloc[test_idx].reset_index(drop=True)
    else:
        raise ValueError(f"Unknown protocol: {protocol!r}")

    Xtr, Xval, Xte, feat_names = _preprocess_features(df_train, df_val, df_test)
    y_train = _encode_labels(df_train["attack"], task)
    y_val = _encode_labels(df_val["attack"], task)
    y_test = _encode_labels(df_test["attack"], task)

    class_names = ["normal", "attack"] if task == "binary" else CLASS_NAMES
    return Dataset(
        X_train=torch.from_numpy(Xtr),
        y_train=torch.from_numpy(y_train),
        X_val=torch.from_numpy(Xval),
        y_val=torch.from_numpy(y_val),
        X_test=torch.from_numpy(Xte),
        y_test=torch.from_numpy(y_test),
        df_train=df_train, df_val=df_val, df_test=df_test,
        feature_names=feat_names, class_names=class_names,
    )
