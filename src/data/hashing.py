"""Outils de hachage perceptuel (pHash 64 bits sur 8 orientations) et déduplication."""

import hashlib
from typing import Optional, Tuple

import numpy as np
from PIL import Image
from scipy.fft import dct
from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import connected_components

try:
    import imagehash as _imagehash
except ImportError:  # pragma: no cover
    _imagehash = None

_T = Image.Transpose
ORIENTATIONS = [
    None,
    _T.ROTATE_90,
    _T.ROTATE_180,
    _T.ROTATE_270,
    _T.FLIP_LEFT_RIGHT,
    _T.FLIP_TOP_BOTTOM,
    _T.TRANSPOSE,
    _T.TRANSVERSE,
]


def compute_phash_bits(img: Image.Image, hash_size: int = 8, highfreq_factor: int = 4) -> np.ndarray:
    """Calcule le pHash 64 bits d'une image PIL (compatible imagehash.phash)."""
    if _imagehash is not None:
        return _imagehash.phash(img, hash_size=hash_size, highfreq_factor=highfreq_factor).hash.flatten().astype(np.float32)

    img_size = hash_size * highfreq_factor
    im = img.convert("L").resize((img_size, img_size), Image.Resampling.LANCZOS)
    pixels = np.asarray(im, dtype=np.float64)
    d = dct(dct(pixels, axis=0), axis=1)
    dct_low = d[:hash_size, :hash_size]
    med = np.median(dct_low)
    return (dct_low > med).flatten().astype(np.float32)


def hash_variants(img: Image.Image) -> np.ndarray:
    """Calcule le pHash 64 bits sous les 8 orientations diédrales -> tableau (8, 64)."""
    small = img.copy()
    small.thumbnail((256, 256))
    return np.stack([compute_phash_bits(small if t is None else small.transpose(t)) for t in ORIENTATIONS])


def bits_to_hex(bits: np.ndarray) -> str:
    """Convertit un vecteur binaire de 64 bits en chaîne hexadécimale de 16 caractères."""
    return "%016x" % int("".join(str(int(b)) for b in bits), 2)


def hex_to_bits(hex_str: str) -> np.ndarray:
    """Convertit une chaîne hexadécimale de 16 caractères en vecteur float32 de 64 bits."""
    return np.array([int(b) for b in bin(int(hex_str, 16))[2:].zfill(64)], dtype=np.float32)


def min_hamming_matrix(hashes_a: np.ndarray, hashes_b: Optional[np.ndarray] = None) -> np.ndarray:
    """Distance de Hamming minimale sur les 8 orientations entre deux ensembles (N, 8, 64) et (M, 8, 64)."""
    if hashes_b is None:
        hashes_b = hashes_a
    if len(hashes_a) == 0 or len(hashes_b) == 0:
        return np.zeros((len(hashes_a), len(hashes_b)), dtype=np.float32)

    base_a = hashes_a[:, 0, :]
    dist = np.full((len(hashes_a), len(hashes_b)), 64.0, dtype=np.float32)
    for v in range(hashes_b.shape[1]):
        hb_v = hashes_b[:, v, :]
        d = 64.0 - (base_a @ hb_v.T + (1.0 - base_a) @ (1.0 - hb_v).T)
        dist = np.minimum(dist, d)
    return dist


def dedup_groups(hashes: np.ndarray, threshold: int = 4) -> Tuple[np.ndarray, list]:
    """Regroupe les quasi-doublons par composantes connexes et retient 1 image par groupe."""
    if len(hashes) == 0:
        return np.zeros((0,), dtype=np.int32), []
    dist = min_hamming_matrix(hashes)
    _, labels = connected_components(csr_matrix(dist <= threshold), directed=False)
    first = {}
    for idx, grp in enumerate(labels):
        first.setdefault(int(grp), idx)
    return labels, sorted(first.values())


def sha256_file(path: str) -> str:
    """Calcule l'empreinte SHA-256 d'un fichier."""
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()
