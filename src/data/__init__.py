"""Utilitaires de préparation, déduplication et vérification des données AgroSynth Gen."""

from .constants import (
    CLASSES,
    CLASS_NAMES,
    CLASS_TO_IDX,
    DEFAULT_HASH_THR,
    DEFAULT_N_TEST,
    DEFAULT_N_TRAIN,
    DEFAULT_N_TRAIN_EXT,
    DEFAULT_N_VAL,
    DEFAULT_SEED,
    DEFAULT_SIZES,
    IDX_TO_CLASS,
)
from .hashing import (
    bits_to_hex,
    compute_phash_bits,
    dedup_groups,
    hash_variants,
    hex_to_bits,
    min_hamming_matrix,
    sha256_file,
)
from .manifests import (
    add_relative_paths,
    export_split_manifests,
    split_folder_name,
    verify_label_consistency,
    verify_split_isolation,
)

__all__ = [
    "CLASSES",
    "CLASS_NAMES",
    "CLASS_TO_IDX",
    "IDX_TO_CLASS",
    "DEFAULT_SEED",
    "DEFAULT_HASH_THR",
    "DEFAULT_SIZES",
    "DEFAULT_N_TRAIN",
    "DEFAULT_N_TRAIN_EXT",
    "DEFAULT_N_VAL",
    "DEFAULT_N_TEST",
    "compute_phash_bits",
    "hash_variants",
    "bits_to_hex",
    "hex_to_bits",
    "min_hamming_matrix",
    "dedup_groups",
    "sha256_file",
    "add_relative_paths",
    "export_split_manifests",
    "split_folder_name",
    "verify_label_consistency",
    "verify_split_isolation",
]
