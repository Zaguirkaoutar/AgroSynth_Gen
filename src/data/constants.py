"""Constantes canoniques du jeu de données AgroSynth Gen."""

from typing import Dict, List, Tuple

# nom canonique : (dossier PlantVillage, dossier PlantDoc)
CLASSES: Dict[str, Tuple[str, str]] = {
    "Tomato_Bacterial_Spot": ("Tomato_Bacterial_spot", "Tomato leaf bacterial spot"),
    "Tomato_Early_Blight": ("Tomato_Early_blight", "Tomato Early blight leaf"),
    "Tomato_Healthy": ("Tomato_healthy", "Tomato leaf"),
    "Tomato_Late_Blight": ("Tomato_Late_blight", "Tomato leaf late blight"),
    "Tomato_Leaf_Mold": ("Tomato_Leaf_Mold", "Tomato mold leaf"),
    "Tomato_Septoria_Leaf_Spot": ("Tomato_Septoria_leaf_spot", "Tomato Septoria leaf spot"),
}

CLASS_NAMES: List[str] = sorted(CLASSES.keys())
CLASS_TO_IDX: Dict[str, int] = {name: idx for idx, name in enumerate(CLASS_NAMES)}
IDX_TO_CLASS: Dict[int, str] = {idx: name for idx, name in enumerate(CLASS_NAMES)}

DEFAULT_SEED = 42
DEFAULT_HASH_THR = 4
DEFAULT_SIZES = (128, 256)
DEFAULT_N_TRAIN = 150
DEFAULT_N_TRAIN_EXT = 300
DEFAULT_N_VAL = 75
DEFAULT_N_TEST = 75

IMAGE_EXTENSIONS = (".jpg", ".jpeg", ".png")
