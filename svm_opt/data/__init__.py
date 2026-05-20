from .breast_cancer import load_breast_cancer_dataset
from .loaders import DatasetBundle, load_dataset
from .synthetic import load_synthetic_dataset

_DATASET_LOADERS = {
    "synthetic": load_synthetic_dataset,
    "breast_cancer": load_breast_cancer_dataset,
}

_ALIASES = {
    "synthetic_svm": "synthetic",
    "breast-cancer": "breast_cancer",
    "breast": "breast_cancer",
    "wdbc": "breast_cancer",
}


def normalize_dataset_name(dataset_name):
    key = dataset_name.strip().lower()
    return _ALIASES.get(key, key)


def get_dataset(dataset_name):
    key = normalize_dataset_name(dataset_name)
    if key not in _DATASET_LOADERS:
        available = ", ".join(sorted(_DATASET_LOADERS))
        raise ValueError(f"Unknown dataset '{dataset_name}'. Available datasets: {available}.")
    return _DATASET_LOADERS[key]


def available_datasets():
    return tuple(sorted(_DATASET_LOADERS))


__all__ = [
    "DatasetBundle",
    "available_datasets",
    "get_dataset",
    "load_dataset",
    "load_synthetic_dataset",
    "load_breast_cancer_dataset",
]
