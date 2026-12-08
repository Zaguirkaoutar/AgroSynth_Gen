"""Tests d'intégrité des données, des manifestes et du pipeline de préparation (partie Nawal)."""

import json
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np
import pandas as pd
from PIL import Image

ROOT_DIR = Path(__file__).resolve().parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from scripts.prepare_data import prepare_pipeline
from src.data import (
    CLASSES,
    CLASS_NAMES,
    CLASS_TO_IDX,
    verify_label_consistency,
    verify_split_isolation,
)


class TestCommittedDatasetIntegrity(unittest.TestCase):
    """Vérifie les données, manifestes et contrôles anti-fuite présents dans data/."""

    def setUp(self) -> None:
        self.data_dir = ROOT_DIR / "data"
        self.reports_dir = ROOT_DIR / "reports"

    def test_manifests_exist_and_counts_match(self) -> None:
        expected = {
            "metadata.csv": 2397,
            "train.csv": 900,
            "val.csv": 450,
            "test.csv": 450,
            "external_plantdoc.csv": 597,
        }
        for filename, count in expected.items():
            p = self.data_dir / filename
            self.assertTrue(p.is_file(), f"Manifeste manquant : {p}")
            df = pd.read_csv(p)
            self.assertEqual(len(df), count, f"Nombre de lignes inattendu dans {filename}")

            if filename != "metadata.csv":
                pm = self.data_dir / "metadata" / filename
                self.assertTrue(pm.is_file(), f"Copie metadata manquante : {pm}")
                self.assertEqual(len(pd.read_csv(pm)), count)

    def test_labels_and_isolation_on_metadata(self) -> None:
        df = pd.read_csv(self.data_dir / "metadata.csv")
        label_report = verify_label_consistency(
            df,
            class_to_idx=CLASS_TO_IDX,
            class_names_path=str(self.data_dir / "class_names.json"),
            dataset_json_path=str(self.data_dir / "train" / "dataset.json"),
        )
        self.assertEqual(label_report["num_classes"], 6)
        self.assertEqual(label_report["label_mismatches"], 0)
        self.assertEqual(label_report["dataset_json_entries"], 900)

        iso_report = verify_split_isolation(df)
        self.assertEqual(iso_report["exact_phash_pv_cross_split"], 0)
        self.assertEqual(iso_report["group_pv_cross_split"], 0)
        self.assertEqual(iso_report["exact_phash_pv_vs_pd"], 0)

    def test_audit_reports_exist(self) -> None:
        audit_json = self.reports_dir / "audit_resume.json"
        self.assertTrue(audit_json.is_file())
        with open(audit_json, encoding="utf-8") as f:
            audit = json.load(f)
        self.assertEqual(audit["isolation_verification"]["near_dups_pv_vs_pd_le_thr"], 0)
        for pair in ("train_vs_val", "train_vs_test", "val_vs_test"):
            self.assertEqual(
                audit["isolation_verification"]["pv_split_pairs"][pair]["near_dups_le_thr"],
                0,
            )


class TestPreparePipelineSynthetic(unittest.TestCase):
    """Teste prepare_pipeline sur un jeu synthétique (128/256, doublons cross-dataset, reproductibilité)."""

    @staticmethod
    def _make_textured_image(rng: np.random.Generator, width: int, height: int) -> Image.Image:
        # Grille aléatoire multi-échelle pour garantir des pHash distincts
        grid = rng.integers(0, 256, size=(16, 16, 3), dtype=np.uint8)
        base = Image.fromarray(grid, mode="RGB").resize((width, height), Image.Resampling.BILINEAR)
        arr = np.asarray(base, dtype=np.float32)
        noise = rng.normal(0, 12, size=(height, width, 3))
        return Image.fromarray(np.clip(arr + noise, 0, 255).astype(np.uint8), mode="RGB")

    def test_end_to_end_reproducible_128_256_and_dedup(self) -> None:
        rng = np.random.default_rng(1234)
        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            pv_root = tmp_path / "raw_pv"
            pd_root = tmp_path / "raw_pd"
            out_a = tmp_path / "out_a"
            rep_a = tmp_path / "rep_a"
            out_b = tmp_path / "out_b"
            rep_b = tmp_path / "rep_b"

            shared_cross_img = self._make_textured_image(rng, 256, 256)

            for cls_idx, cls_name in enumerate(CLASS_NAMES):
                pv_dir_name, pd_dir_name = CLASSES[cls_name]
                pv_cls_dir = pv_root / pv_dir_name
                pd_train_dir = pd_root / "train" / pd_dir_name
                pd_test_dir = pd_root / "test" / pd_dir_name
                pv_cls_dir.mkdir(parents=True, exist_ok=True)
                pd_train_dir.mkdir(parents=True, exist_ok=True)
                pd_test_dir.mkdir(parents=True, exist_ok=True)

                # 10 images distinctes PlantVillage (256x256) + 1 quasi-doublon tourné sur la classe 0
                for i in range(10):
                    im = shared_cross_img if (cls_idx == 0 and i == 0) else self._make_textured_image(rng, 256, 256)
                    im.save(pv_cls_dir / f"pv_{i}.jpg")
                    if cls_idx == 0 and i == 1:
                        im.rotate(90).save(pv_cls_dir / "pv_1_rot90.jpg")

                # 2 images PlantDoc (320x240) + 1 copie exacte PV->PD sur la classe 0 qui doit être exclue
                self._make_textured_image(rng, 320, 240).save(pd_train_dir / "pd_tr_0.jpg")
                self._make_textured_image(rng, 280, 280).save(pd_test_dir / "pd_te_0.jpg")
                if cls_idx == 0:
                    shared_cross_img.rotate(180).save(pd_test_dir / "pd_leak_copy.jpg")

            res_a = prepare_pipeline(
                pv_root=pv_root,
                pd_root=pd_root,
                out_dir=out_a,
                reports_dir=rep_a,
                sizes=(128, 256),
                seed=42,
                n_train=3,
                n_train_ext=5,
                n_val=2,
                n_test=2,
                hash_thr=4,
            )
            res_b = prepare_pipeline(
                pv_root=pv_root,
                pd_root=pd_root,
                out_dir=out_b,
                reports_dir=rep_b,
                sizes=(128, 256),
                seed=42,
                n_train=3,
                n_train_ext=5,
                n_val=2,
                n_test=2,
                hash_thr=4,
            )

            # Le doublon cross-dataset PV <-> PlantDoc (tourné 180°) doit avoir été détecté et exclu
            self.assertGreaterEqual(res_a["pv_vs_pd_excluded_count"], 1)

            # Vérifier les deux résolutions et la reproductibilité des partitions
            for size in (128, 256):
                sub_a = out_a / f"{size}x{size}"
                sub_b = out_b / f"{size}x{size}"
                self.assertTrue((sub_a / "train.csv").is_file())
                self.assertTrue((sub_a / "val.csv").is_file())
                self.assertTrue((sub_a / "test.csv").is_file())
                self.assertTrue((sub_a / "metadata" / "train_300.csv").is_file())
                self.assertTrue((sub_a / "metadata" / "train_full.csv").is_file())

                meta_a = pd.read_csv(sub_a / "metadata.csv")
                meta_b = pd.read_csv(sub_b / "metadata.csv")
                self.assertEqual(meta_a["original_file"].tolist(), meta_b["original_file"].tolist())

                # Vérifier taille réelle d'une image Train 128 vs 256
                sample_train = meta_a[meta_a["split"] == "train"].iloc[0]
                img_path = sub_a / "train" / sample_train["classe"] / sample_train["image_name"]
                with Image.open(img_path) as im:
                    self.assertEqual(im.size, (size, size))

            # Vérifier rapport des résolutions d'origine
            res_orig = pd.read_csv(rep_a / "resolutions_origine.csv")
            self.assertIn("pct_non_square", res_orig.columns)


if __name__ == "__main__":
    unittest.main()
