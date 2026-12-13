"""Build a 100% Microsoft PowerPoint-native 10-slide 16:9 presentation
(reports/presentation/presentation.pptx) using python-pptx, with large real visuals,
clean traced tables, and native speaker notes (spoken script, duration, speaker, 7 Q&A)."""

from __future__ import annotations

import io
from pathlib import Path

from PIL import Image
from pptx import Presentation
from pptx.dml.color import RGBColor
from pptx.enum.shapes import MSO_SHAPE
from pptx.enum.text import MSO_ANCHOR, PP_ALIGN
from pptx.oxml.ns import qn
from pptx.oxml.xmlchemy import OxmlElement
from pptx.util import Inches, Pt

ROOT = Path(__file__).resolve().parents[1]
OUT_PPTX = ROOT / "reports/presentation/presentation.pptx"
THUMB_SRC = ROOT / "reports/transfer_t4/100/fakes000040_6x6.png"

# Palette
C_DARK = RGBColor(0x1B, 0x43, 0x32)
C_PRIMARY = RGBColor(0x2D, 0x6A, 0x4F)
C_ACCENT = RGBColor(0x52, 0xB7, 0x88)
C_LIGHT_BG = RGBColor(0xF4, 0xF7, 0xF5)
C_CARD = RGBColor(0xFF, 0xFF, 0xFF)
C_SOFT_GREEN = RGBColor(0xE8, 0xF5, 0xEE)
C_GREEN_BG = RGBColor(0xDC, 0xFC, 0xE7)
C_BORDER = RGBColor(0xCB, 0xD5, 0xE1)
C_TEXT = RGBColor(0x1E, 0x29, 0x3B)
C_MUTED = RGBColor(0x47, 0x55, 0x69)
C_AMBER = RGBColor(0xB4, 0x53, 0x09)
C_AMBER_BG = RGBColor(0xFE, 0xF3, 0xC7)
C_RED = RGBColor(0x99, 0x1B, 0x1B)
C_RED_BG = RGBColor(0xFE, 0xE2, 0xE2)
C_WHITE = RGBColor(0xFF, 0xFF, 0xFF)
C_SUBTITLE = RGBColor(0xD8, 0xF3, 0xDC)
C_ROW_ALT = RGBColor(0xF1, 0xF5, 0xF9)


def set_slide_bg(slide, color: RGBColor) -> None:
    bg = slide.background
    fill = bg.fill
    fill.solid()
    fill.fore_color.rgb = color


def add_rect(slide, x: float, y: float, w: float, h: float, fill: RGBColor | None = None, border: RGBColor | None = None, rounded: bool = False, border_pt: float = 0.75):
    stype = MSO_SHAPE.ROUNDED_RECTANGLE if rounded else MSO_SHAPE.RECTANGLE
    shp = slide.shapes.add_shape(stype, Inches(x), Inches(y), Inches(w), Inches(h))
    if rounded and len(shp.adjustments) > 0:
        shp.adjustments[0] = 0.04
    if fill is not None:
        shp.fill.solid()
        shp.fill.fore_color.rgb = fill
    else:
        shp.fill.background()
    if border is not None:
        shp.line.color.rgb = border
        shp.line.width = Pt(border_pt)
    else:
        shp.line.fill.background()
    shp.shadow.inherit = False
    return shp


def add_card(
    slide,
    x: float,
    y: float,
    w: float,
    h: float,
    paragraphs: list[dict],
    fill: RGBColor | None = None,
    border: RGBColor | None = None,
    rounded: bool = False,
    anchor=MSO_ANCHOR.TOP,
    margin_lr: float = 0.12,
    margin_tb: float = 0.08,
):
    shp = add_rect(slide, x, y, w, h, fill=fill, border=border, rounded=rounded)
    tf = shp.text_frame
    tf.word_wrap = True
    tf.vertical_anchor = anchor
    tf.margin_left = Inches(margin_lr)
    tf.margin_right = Inches(margin_lr)
    tf.margin_top = Inches(margin_tb)
    tf.margin_bottom = Inches(margin_tb)

    for idx, pspec in enumerate(paragraphs):
        p = tf.paragraphs[0] if idx == 0 else tf.add_paragraph()
        align_map = {"l": PP_ALIGN.LEFT, "c": PP_ALIGN.CENTER, "r": PP_ALIGN.RIGHT}
        p.alignment = align_map.get(pspec.get("align", "l"), PP_ALIGN.LEFT)
        p.space_after = Pt(pspec.get("space_after", 4))
        p.space_before = Pt(0)
        text = pspec["text"]
        if pspec.get("bullet"):
            text = "•  " + text
        run = p.add_run()
        run.text = text
        run.font.name = "Calibri"
        run.font.size = Pt(pspec.get("size", 12))
        run.font.bold = pspec.get("bold", False)
        run.font.italic = pspec.get("italic", False)
        run.font.color.rgb = pspec.get("color", C_TEXT)
    return shp


def add_picture_fit(slide, img_path: Path, x: float, y: float, max_w: float, max_h: float, border: bool = True):
    assert img_path.is_file(), f"Missing image: {img_path}"
    with Image.open(img_path) as im:
        iw, ih = im.size
    ratio = min(max_w / iw, max_h / ih)
    dw, dh = iw * ratio, ih * ratio
    dx = x + (max_w - dw) / 2.0
    dy = y + (max_h - dh) / 2.0
    pic = slide.shapes.add_picture(str(img_path), Inches(dx), Inches(dy), width=Inches(dw), height=Inches(dh))
    if border:
        pic.line.color.rgb = C_BORDER
        pic.line.width = Pt(0.75)
    return pic


def _set_cell_borders(cell, hex_color: str = "94A3B8", width_emu: str = "9525") -> None:
    tcPr = cell._tc.get_or_add_tcPr()
    for edge in ("lnL", "lnR", "lnT", "lnB"):
        for old in tcPr.findall(qn(f"a:{edge}")):
            tcPr.remove(old)
    # Insert lnL, lnR, lnT, lnB in exact OOXML CT_TableCellProperties schema order BEFORE fills
    for idx, edge in enumerate(("lnL", "lnR", "lnT", "lnB")):
        ln = OxmlElement(f"a:{edge}")
        ln.set("w", width_emu)
        ln.set("cap", "flat")
        ln.set("cmpd", "sng")
        ln.set("algn", "ctr")
        sf = OxmlElement("a:solidFill")
        clr = OxmlElement("a:srgbClr")
        clr.set("val", hex_color)
        sf.append(clr)
        ln.append(sf)
        tcPr.insert(idx, ln)


def add_table(
    slide,
    x: float,
    y: float,
    w: float,
    h: float,
    headers: list[str],
    rows: list[list[str]],
    col_widths: list[float],
    font_size: float = 10.5,
    highlight_row: int | None = None,
):
    n_rows = 1 + len(rows)
    n_cols = len(headers)
    gframe = slide.shapes.add_table(n_rows, n_cols, Inches(x), Inches(y), Inches(w), Inches(h))
    tbl = gframe.table
    tbl.first_row = False
    tbl.horz_banding = False

    scale = w / sum(col_widths)
    for c_idx, cw in enumerate(col_widths):
        tbl.columns[c_idx].width = Inches(cw * scale)
    row_h = h / n_rows
    for r_idx in range(n_rows):
        tbl.rows[r_idx].height = Inches(row_h)

    def fill_cell(cell, text: str, bg: RGBColor, fg: RGBColor, bold: bool, border_hex: str = "94A3B8"):
        _set_cell_borders(cell, hex_color=border_hex, width_emu="9525")
        cell.fill.solid()
        cell.fill.fore_color.rgb = bg
        cell.vertical_anchor = MSO_ANCHOR.MIDDLE
        cell.margin_left = Inches(0.06)
        cell.margin_right = Inches(0.06)
        cell.margin_top = Inches(0.03)
        cell.margin_bottom = Inches(0.03)
        tf = cell.text_frame
        tf.word_wrap = True
        p = tf.paragraphs[0]
        p.alignment = PP_ALIGN.LEFT
        run = p.add_run()
        run.text = text
        run.font.name = "Calibri"
        run.font.size = Pt(font_size)
        run.font.bold = bold
        run.font.color.rgb = fg

    for c_idx, htext in enumerate(headers):
        fill_cell(tbl.cell(0, c_idx), htext, C_DARK, C_WHITE, True, border_hex="64748B")

    for r_idx, rdata in enumerate(rows):
        for c_idx, val in enumerate(rdata):
            if highlight_row is not None and r_idx == highlight_row:
                bg, fg, bold = C_GREEN_BG, C_DARK, True
            elif "non réalisé" in val.lower():
                bg, fg, bold = C_RED_BG, C_RED, True
            else:
                bg = C_CARD if r_idx % 2 == 0 else C_ROW_ALT
                fg, bold = C_TEXT, False
            fill_cell(tbl.cell(r_idx + 1, c_idx), val, bg, fg, bold, border_hex="94A3B8")

    return gframe


def add_chrome(slide, title: str, subtitle: str, num: int, total: int = 10) -> None:
    set_slide_bg(slide, C_LIGHT_BG)
    add_rect(slide, 0.0, 0.0, 13.333, 0.90, fill=C_DARK)
    add_rect(slide, 0.0, 0.90, 13.333, 0.05, fill=C_ACCENT)
    add_card(slide, 0.45, 0.08, 12.2, 0.48,
             [{"text": title, "size": 21, "bold": True, "color": C_WHITE, "space_after": 0}],
             margin_lr=0.0, margin_tb=0.0)
    add_card(slide, 0.45, 0.54, 12.2, 0.32,
             [{"text": subtitle, "size": 11.5, "italic": True, "color": C_SUBTITLE, "space_after": 0}],
             margin_lr=0.0, margin_tb=0.0)
    add_card(slide, 0.45, 7.12, 10.6, 0.30,
             [{"text": "AgroSynth Gen — StyleGAN2-ADA conditionnel (Tomate, 6 classes) | Chiffres vérifiés sur fichiers", "size": 9, "color": C_MUTED, "space_after": 0}],
             margin_lr=0.0, margin_tb=0.0)
    add_card(slide, 11.7, 7.12, 1.2, 0.30,
             [{"text": f"{num} / {total}", "size": 9.5, "bold": True, "color": C_PRIMARY, "align": "r", "space_after": 0}],
             margin_lr=0.0, margin_tb=0.0)


def set_notes(slide, lines: list[str]) -> None:
    notes_slide = slide.notes_slide
    tf = notes_slide.notes_text_frame
    tf.text = "\n".join(lines)


def main() -> None:
    thumb_buf = io.BytesIO()
    with Image.open(THUMB_SRC) as im:
        im.resize((768, 768), Image.Resampling.LANCZOS).save(thumb_buf, format="PNG", optimize=True)
    thumb_buf.seek(0)

    prs = Presentation()
    prs.slide_width = Inches(13.333)
    prs.slide_height = Inches(7.5)
    blank = prs.slide_layouts[6]

    # Set core metadata cleanly
    prs.core_properties.title = "AgroSynth Gen — Présentation finale (10 diapositives)"
    prs.core_properties.author = "Équipe AgroSynth Gen (Nawal, Hajar, Kaoutar)"

    # ---- SLIDE 1: TITRE & ÉQUIPE ----
    s1 = prs.slides.add_slide(blank)
    set_slide_bg(s1, C_LIGHT_BG)
    add_rect(s1, 0.0, 0.0, 0.42, 7.5, fill=C_ACCENT)
    add_rect(s1, 0.42, 0.0, 12.913, 3.30, fill=C_DARK)
    add_card(s1, 0.90, 0.48, 8.70, 2.55, [
        {"text": "AgroSynth Gen", "size": 42, "bold": True, "color": C_WHITE, "space_after": 8},
        {"text": "Synthèse d'images de maladies foliaires de la tomate par StyleGAN2-ADA conditionnel", "size": 19, "color": C_SUBTITLE, "space_after": 12},
        {"text": "Transfert strict FFHQ-256  •  Données natives 256×256 auditées  •  Bilan honnête à 100 kimg", "size": 12, "italic": True, "color": RGBColor(0xB7, 0xE4, 0xC7), "space_after": 0},
    ], margin_lr=0.0, margin_tb=0.0)
    pic_s1 = s1.shapes.add_picture(thumb_buf, Inches(9.955), Inches(0.28), width=Inches(2.74), height=Inches(2.74))
    pic_s1.line.color.rgb = C_BORDER
    pic_s1.line.width = Pt(0.75)

    add_card(s1, 0.90, 3.72, 3.75, 2.75, [
        {"text": "Nawal", "size": 19, "bold": True, "color": C_DARK, "space_after": 4},
        {"text": "Données & prétraitement", "size": 13.5, "bold": True, "color": C_PRIMARY, "space_after": 10},
        {"text": "Audit anti-fuite, déduplication pHash (8 orientations), export natif 256×256 et Data Card.", "size": 12.5, "color": C_TEXT, "space_after": 0},
    ], fill=C_CARD, border=C_BORDER, rounded=True, anchor=MSO_ANCHOR.MIDDLE)
    add_card(s1, 4.95, 3.72, 3.75, 2.75, [
        {"text": "Hajar", "size": 19, "bold": True, "color": C_DARK, "space_after": 4},
        {"text": "StyleGAN2-ADA & génération", "size": 13.5, "bold": True, "color": C_PRIMARY, "space_after": 10},
        {"text": "Transfert strict FFHQ-256, correctifs Colab PyTorch 2.x, entraînement T4 (100 kimg) et évaluation Val.", "size": 12.5, "color": C_TEXT, "space_after": 0},
    ], fill=C_CARD, border=C_BORDER, rounded=True, anchor=MSO_ANCHOR.MIDDLE)
    add_card(s1, 9.00, 3.72, 3.80, 2.75, [
        {"text": "Kaoutar", "size": 19, "bold": True, "color": C_DARK, "space_after": 4},
        {"text": "Classification & évaluation", "size": 13.5, "bold": True, "color": C_PRIMARY, "space_after": 10},
        {"text": "Évaluations E1–E3 (pilote), filtrage C, rappels par maladie, biais PlantDoc et analyse des limites.", "size": 12.5, "color": C_TEXT, "space_after": 0},
    ], fill=C_CARD, border=C_BORDER, rounded=True, anchor=MSO_ANCHOR.MIDDLE)
    add_card(s1, 0.90, 6.95, 11.9, 0.35, [
        {"text": "Soutenance finale — Projet AgroSynth Gen   |   Durée : 10–12 min + discussion   |   1 / 10", "size": 10, "color": C_MUTED, "align": "r", "space_after": 0},
    ], margin_lr=0.0, margin_tb=0.0)
    set_notes(s1, [
        "[Durée : 45 s — Intervenante : Nawal]",
        "Texte oral : Bonjour à toutes et à tous. Nous vous présentons AgroSynth Gen, notre projet d'IA générative appliqué au diagnostic des maladies foliaires de la tomate.",
        "Notre équipe s'est réparti le travail en trois pôles complémentaires : Nawal sur la préparation et l'audit des données, Hajar sur le transfert et l'entraînement StyleGAN2-ADA sur Colab T4, et Kaoutar sur la classification, le filtrage et l'analyse critique.",
        "En 11 minutes, nous allons exposer nos résultats mesurés jusqu'à 100 kimg, les images et courbes réelles obtenues, ainsi qu'en toute transparence nos limites et les travaux non réalisés.",
    ])

    # ---- SLIDE 2: PROBLÉMATIQUE ET OBJECTIFS ----
    s2 = prs.slides.add_slide(blank)
    add_chrome(s2, "1. Problématique et objectifs", "Générer des feuilles de tomate malades en régime de rareté sous contrainte GPU", 2)
    add_card(s2, 0.45, 1.18, 12.43, 1.48, [
        {"text": "PROBLÉMATIQUE", "size": 12, "bold": True, "color": C_PRIMARY, "space_after": 4},
        {"text": "Comment synthétiser des images natives 256×256 réalistes et fidèles à 6 classes de feuilles de tomate avec seulement 150 exemples d'entraînement par classe, sans fuite de données ni saturation, sur un budget Colab T4 ?", "size": 15.5, "bold": True, "color": C_DARK, "space_after": 0},
    ], fill=C_SOFT_GREEN, border=C_PRIMARY, rounded=True, anchor=MSO_ANCHOR.MIDDLE)
    objs = [
        (0.45, 2.92, "1. Données propres et traçables", "Zéro fuite entre Train, Val, Test et PlantDoc ; suppression de l'agrandissement 128→256 vers des archives natives SHA-256."),
        (6.83, 2.92, "2. Générateur conditionnel stable", "Adapter StyleGAN2-ADA par transfert strict FFHQ-256 (sans broadcast) pour converger en ~2 h 15 sur Tesla T4."),
        (0.45, 5.00, "3. Évaluation objective sur Validation", "Mesurer le KID non biaisé, l'écrêtage brut, les courbes de pertes et les grilles par classe sur val_256.zip (sans toucher Test)."),
        (6.83, 5.00, "4. Rigueur et transparence", "Séparer strictement résultats mesurés, observations visuelles, échecs résolus et volets aval non réalisés."),
    ]
    for cx, cy, ct, cb in objs:
        add_card(s2, cx, cy, 6.05, 1.82, [
            {"text": ct, "size": 15, "bold": True, "color": C_DARK, "space_after": 6},
            {"text": cb, "size": 12.5, "color": C_TEXT, "space_after": 0},
        ], fill=C_CARD, border=C_BORDER, rounded=True, anchor=MSO_ANCHOR.MIDDLE)
    set_notes(s2, [
        "[Durée : 1 min — Intervenante : Nawal]",
        "Texte oral : En phytopathologie, l'annotation par des experts est coûteuse, certaines maladies sont rares et les modèles entraînés sur PlantVillage généralisent mal sur le terrain (PlantDoc).",
        "Nous simulons donc une rareté contrôlée à 150 images par classe et poursuivons quatre objectifs : garantir des données natives sans fuite, stabiliser la synthèse par transfert sur T4, mesurer proprement les gains sur validation, et rapporter sans détour nos limites.",
        "Question probable : Pourquoi simuler une rareté à 150 images/classe alors que PlantVillage en contient 9 316 ?",
        "Réponse : Le plafond à 150/classe isole volontairement un scénario de maladie rare à effectifs équilibrés ; nous conservons par ailleurs les 8 406 clusters Train admissibles sans fuite dans reports/train_full_admissible.csv.",
    ])

    # ---- SLIDE 3: DATASET AVANT / APRÈS ----
    s3 = prs.slides.add_slide(blank)
    add_chrome(s3, "2. Dataset avant / après : audit anti-fuite et 256×256 natif", "Correction de l'agrandissement 128→256 (MAE 8,17/255) et vérification zéro-fuite (reports/data_checks.md)", 3)
    add_picture_fit(s3, ROOT / "reports/figures_rapport/dataset_before_after.png", 0.40, 1.12, 8.20, 5.82)
    add_card(s3, 8.82, 1.12, 4.08, 1.75, [
        {"text": "9 350 → 9 316 (−34 doublons)", "size": 14.5, "bold": True, "color": C_DARK, "space_after": 4},
        {"text": "14 exacts + 20 pHash ≤ 4 (8 orient.).", "size": 11.5, "bullet": True, "space_after": 2},
        {"text": "0 fuite Train/Val/Test et PV↔PD.", "size": 11.5, "bullet": True, "color": C_PRIMARY, "bold": True, "space_after": 0},
    ], fill=C_CARD, border=C_BORDER, rounded=True)
    add_card(s3, 8.82, 3.05, 4.08, 1.85, [
        {"text": "Partitions & rareté simulée", "size": 14.5, "bold": True, "color": C_DARK, "space_after": 4},
        {"text": "900 Train (150/cl.) • 450 Val • 450 Test.", "size": 11.5, "bullet": True, "space_after": 2},
        {"text": "8 406 clusters Train admissibles listés.", "size": 11.5, "bullet": True, "space_after": 2},
        {"text": "PlantDoc externe : 597 (595 évaluées).", "size": 11.5, "bullet": True, "space_after": 0},
    ], fill=C_CARD, border=C_BORDER, rounded=True)
    add_card(s3, 8.82, 5.08, 4.08, 1.86, [
        {"text": "Avant → Après 256×256 natif", "size": 14.5, "bold": True, "color": C_AMBER, "space_after": 4},
        {"text": "Avant : train_rebuilt.zip agrandi 128→256 (MAE 8,17/255).", "size": 11, "bullet": True, "space_after": 2},
        {"text": "Après : train_256.zip & val_256.zip natifs, SHA-256 vérifiés, 0 agrandissement.", "size": 11, "bullet": True, "bold": True, "color": C_DARK, "space_after": 0},
    ], fill=C_AMBER_BG, border=C_AMBER, rounded=True)
    set_notes(s3, [
        "[Durée : 1 min 15 s — Intervenante : Nawal]",
        "Texte oral : L'audit complet des 9 350 images brutes PlantVillage reproduit exactement le retrait de 34 doublons intra-classe sur 8 orientations, avec zéro fuite entre Train, Val, Test et PlantDoc.",
        "Point décisif illustré à gauche : l'archive historique du pilote venait de PNG 128 agrandis en 256 par Lanczos, perdant les fines textures de lésions (erreur moyenne 8,17 sur 255). Nous avons réexporté train_256.zip et val_256.zip directement depuis les sources natives 256×256, verrouillés par SHA-256.",
        "Nous avons aussi mesuré un fort biais d'arrière-plan dans PlantVillage (écart-type de bordure ~9 sur Bacterial_Spot contre ~40 sur Late_Blight) et exclu 1 doublon exact inter-classes dans PlantDoc (595 images évaluées).",
    ])

    # ---- SLIDE 4: ÉTAT DE L'ART ----
    s4 = prs.slides.add_slide(blank)
    add_chrome(s4, "3. État de l'art et justification du choix", "Positionnement face aux modèles de référence et lien avec l'article IEEE en anglais", 4)
    add_table(
        s4, 0.45, 1.15, 12.43, 3.85,
        ["Modèle / Travail", "Apport clé", "Limite en données rares agricoles", "Choix AgroSynth"],
        [
            ["GAN / cGAN (2014)", "Jeu minimax ; conditionnement c", "Instabilité, textures 256×256 limitées", "Écarté (résolution)"],
            ["StyleGAN / StyleGAN2 (2019–20)", "Mapping w, démodulation, R1/PL", "Sur-apprentissage rapide de D sur 900 img.", "Base architecturale"],
            ["Transfer GAN / FreezeD (2018–20)", "Fine-tuning accéléré ; gel bas D", "Sans ADA : overfit ; gel fixe rigide face→feuille", "Transfert retenu (sans gel)"],
            ["StyleGAN2-ADA (Karras 2020)", "Augmentation adaptative bgc (r_t=0,6)", "Coût GPU ; transfert c_dim 0→6 non sécurisé", "Retenu + wrapper strict"],
            ["AgroSynth Gen (ce travail)", "Natifs 256 + transfert FFHQ + KID Val", "1 config (γ=1), 1 seed, cond. faible à 100 kimg", "Article IEEE (4–6 p., EN)"],
        ],
        col_widths=[2.85, 3.05, 3.85, 2.68],
        font_size=11.0,
        highlight_row=4,
    )
    add_card(s4, 0.45, 5.20, 12.43, 1.72, [
        {"text": "Pourquoi StyleGAN2-ADA + transfert strict FFHQ-256 ?", "size": 14, "bold": True, "color": C_DARK, "space_after": 4},
        {"text": "1) StyleGAN2 capture les fines nervures 256×256 ; 2) ADA évite le sur-apprentissage de D sur 900 images ;", "size": 11.8, "color": C_TEXT, "space_after": 2},
        {"text": "3) Le transfert FFHQ évite l'échec from scratch (pilote A : FID 382, écrêt. 80 %) ; 4) Le KID est non biaisé à N=450.", "size": 11.8, "color": C_TEXT, "space_after": 5},
        {"text": "Article scientifique IEEE (anglais, 2 colonnes) : reports/ieee/article_ieee.tex — mêmes chiffres vérifiés et bibliographie complète.", "size": 11, "italic": True, "color": C_PRIMARY, "space_after": 0},
    ], fill=C_SOFT_GREEN, border=C_PRIMARY, rounded=True, anchor=MSO_ANCHOR.MIDDLE)
    set_notes(s4, [
        "[Durée : 1 min — Intervenante : Hajar]",
        "Texte oral : Notre choix s'appuie sur une analyse comparative de l'état de l'art. Les GAN et cGAN simples manquent de finesse à 256×256 ; StyleGAN2 sans ADA sur-apprend immédiatement sur 900 images ; et l'entraînement depuis zéro a échoué sur notre budget T4.",
        "Nous combinons donc StyleGAN2-ADA avec un transfert strict depuis FFHQ-256, sans activer FreezeD pour laisser toutes les couches du discriminateur s'adapter du domaine visages au domaine végétal.",
        "Enfin, nous utilisons le KID non biaisé comme critère principal sur notre validation de 450 images. L'ensemble de cette démarche est rédigé dans notre article IEEE en anglais.",
    ])

    # ---- SLIDE 5: MODÈLE ET PIPELINE ----
    s5 = prs.slides.add_slide(blank)
    add_chrome(s5, "4. Meilleur modèle et pipeline complète (entrée → sortie)", "Architecture StyleGAN2-ADA paper256 (--cond=1) — Tailles et canaux lus dans networks.py et 20/log.txt", 5)
    add_picture_fit(s5, ROOT / "reports/figures_rapport/pipeline_architecture.png", 0.40, 1.08, 12.53, 4.45)
    add_card(s5, 0.45, 5.66, 12.43, 1.32, [
        {"text": "Tailles vérifiées dans le code & transfert sans broadcast (src/gan/transfer.py)", "size": 13, "bold": True, "color": C_DARK, "space_after": 4},
        {"text": "Mapping : z(512) + embed(c:6→512) → 8 FC (fp32) → W⁺ (14×512)  •  Synthesis : C(r) = 512 (4²–32²), 256 (64²), 128 (128²), 64 (256²) → 3 RGB  •  D : ResNet + mbstd(8) + proj. D.mapping (26,4M)  •  Transfert strict : G/G_ema 143/146 (97,91 %), D 62/82 (91,02 %), broadcast D.b4.out (1,512)→(512,512) bloqué.", "size": 11.2, "color": C_TEXT, "space_after": 0},
    ], fill=C_CARD, border=C_BORDER, rounded=True)
    set_notes(s5, [
        "[Durée : 1 min 15 s — Intervenante : Hajar]",
        "Texte oral : Voici la pipeline complète qui produit notre meilleur snapshot à 100 kimg. En entrée, les 900 images natives doublées par miroir horizontal (1 800 vues), le bruit z de dimension 512, le label one-hot à 6 classes et le checkpoint FFHQ-256.",
        "Notre wrapper src/gan/transfer.py bloque un piège critique de PyTorch : le broadcast silencieux de D.b4.out (1,512) vers (512,512). Il reprend exactement 97,91 % des valeurs de G et 91,02 % de D.",
        "Dans paper256, le mapping 8 couches projette [z, e(c)] en 14 vecteurs de style de taille 512 ; la synthèse passe de 4×4 (512 canaux, FP32) à 256×256 (64 canaux, FP16 dès 32×32) ; en sortie, seul G_ema (demi-vie 20 kimg) génère à troncature 0,7.",
    ])

    # ---- SLIDE 6: ENTRAÎNEMENT COLAB T4 & COURBES ----
    s6 = prs.slides.add_slide(blank)
    add_chrome(s6, "5. Entraînement sur Colab T4 : ressources et courbes réelles", "Segments 20 + 40 + 40 = 100 kimg (stats.jsonl) — Stabilité des pertes et signature des reprises ADA", 6)
    add_picture_fit(s6, ROOT / "reports/transfer_t4/transfer_losses.png", 0.40, 1.06, 12.53, 3.85)
    add_card(s6, 0.45, 5.04, 6.08, 1.96, [
        {"text": "Environnement & ressources mesurées (logs T4)", "size": 13.5, "bold": True, "color": C_DARK, "space_after": 5},
        {"text": "Colab Tesla T4 • Python 3.13.18 • PyTorch 2.14.1+cu130 • NVlabs d72cc7d.", "size": 11.5, "bullet": True, "space_after": 4},
        {"text": "Durées exactes : 27 m 36 s + 53 m 34 s + 53 m 38 s = 2 h 14 m 48 s (76,4 s/kimg).", "size": 11.5, "bullet": True, "bold": True, "space_after": 4},
        {"text": "VRAM GPU : pic 9,14 Go (tick 0) ; régime établi 4,79–4,91 Go (FP16 ≥32²).", "size": 11.5, "bullet": True, "bold": True, "color": C_PRIMARY, "space_after": 0},
    ], fill=C_CARD, border=C_BORDER, rounded=True, anchor=MSO_ANCHOR.MIDDLE)
    add_card(s6, 6.80, 5.04, 6.08, 1.96, [
        {"text": "Paramètres, correctifs et effet des reprises", "size": 13.5, "bold": True, "color": C_DARK, "space_after": 5},
        {"text": "paper256, batch=16, lr=0,0025, mirror=1, ADA bgc, γ=1 (temps), seed=42.", "size": 11.5, "bullet": True, "space_after": 4},
        {"text": "2 patchs Colab PyTorch 2.x (custom_ops.py, misc.py) ; repli conv2d_gradfix.", "size": 11.5, "bullet": True, "space_after": 4},
        {"text": "Chaque reprise remet Adam et ADA p→0 (pics r_t 0,83 / 0,94 puis retour ~0,65).", "size": 11.5, "bullet": True, "color": C_AMBER, "bold": True, "space_after": 0},
    ], fill=C_CARD, border=C_BORDER, rounded=True, anchor=MSO_ANCHOR.MIDDLE)
    set_notes(s6, [
        "[Durée : 1 min 15 s — Intervenante : Hajar]",
        "Texte oral : Voici les courbes réelles extraites des fichiers stats.jsonl des trois segments cumulés sur Colab T4, pour une durée totale exacte de 2 heures 14 minutes 48 secondes à 76,4 secondes par kimg en régime établi.",
        "La mémoire GPU reste très maîtrisée : 9,14 Go au pic d'initialisation du tick 0, puis 4,79 à 4,91 Go seulement en entraînement grâce à la précision mixte FP16 dès 32×32.",
        "Les pertes G et D restent stables (contrairement à la divergence à 8,39 de l'ancien pilote), R1 reste autour de 0,24 et Path Length sous 0,02. On voit très clairement sur le panneau de droite la signature des deux reprises --resume : ADA p repart à zéro, créant un pic transitoire de r_t corrigé dès que p remonte vers 0,20–0,225.",
    ])

    # ---- SLIDE 7: RÉSULTATS ET GAIN ----
    s7 = prs.slides.add_slide(blank)
    add_chrome(s7, "6. Résultats quantitatifs et analyse du gain sur Validation", "Évaluation sur val_256.zip (450 vs 450, ψ=0,7, seed 42, comparison_val.json)", 7)
    add_picture_fit(s7, ROOT / "reports/transfer_t4/transfer_val_metrics.png", 0.40, 1.06, 12.53, 3.45)
    add_table(
        s7, 0.45, 4.60, 12.43, 1.76,
        ["Modèle / Segment", "kimg", "KID Val (principal)", "KID sub. (±σ)", "FID Val* (N=450)", "Écrêtage brut"],
        [
            ["gamma1_20kimg (transfert)", "20", "0,2578", "0,2591 ± 0,0093", "254,62*", "0,01 % (0,0 %)"],
            ["gamma1_60kimg (20+40)", "60", "0,0285", "0,0286 ± 0,0032", "61,11*", "0,11 % (0,1 %)"],
            ["gamma1_100kimg (meilleur)", "100", "0,0232", "0,0232 ± 0,0033", "54,09*", "0,17 % (0,2 %)"],
            ["Essai --gamma=10", "—", "non réalisé", "non réalisé", "non réalisé", "non réalisé"],
            ["Pilote A† (128 agr., Train)", "1,008", "0,5249† (60/60)", "—", "382,39† (600/900)", "80,13 %†"],
        ],
        col_widths=[2.95, 0.90, 2.15, 2.25, 2.15, 2.03],
        font_size=9.8,
        highlight_row=2,
    )
    add_card(s7, 0.45, 6.44, 12.43, 0.60, [
        {"text": "Gain (avec prudence) : KID ÷11,1 de 20 à 100 kimg (0,2578→0,0232), écrêtage quasi nul (0,17 %). De 60 à 100 kimg : baisse légère sur 1 seule seed (non démontrée significative). *FID Val biaisé à N=450 (pas de fid50k_full). †Pilote A : protocole distinct indicatif.", "size": 9.8, "bold": True, "color": C_AMBER, "space_after": 0},
    ], fill=C_AMBER_BG, border=C_AMBER, margin_lr=0.10, margin_tb=0.04, anchor=MSO_ANCHOR.MIDDLE)
    set_notes(s7, [
        "[Durée : 1 min 15 s — Intervenante : Hajar]",
        "Texte oral : Sur les 450 images natives de validation, le KID non biaisé passe de 0,2578 à 20 kimg à 0,0285 à 60 kimg, puis 0,0232 à 100 kimg, soit une division par 11,1 avec un écrêtage brut de seulement 0,17 %.",
        "Note transparente sur le FID : les fichiers JSON d'évaluation enregistrent aussi un FID sur Val qui baisse de 254,62 à 54,09, mais nous le présentons strictement à titre indicatif car le FID est biaisé à N=450, et aucun fid50k_full n'a été calculé pendant l'entraînement.",
        "Surtout, restons prudents : de 60 à 100 kimg, le gain est léger (0,0285 à 0,0232) avec un chevauchement des écarts-types sous-échantillonnés, et n'est pas démontré significatif sur une seule graine.",
    ])

    # ---- SLIDE 8: IMAGES OBTENUES ----
    s8 = prs.slides.add_slide(blank)
    add_chrome(s8, "7. Images obtenues : transition de FFHQ aux feuilles (20 → 100 kimg)", "Grille réelle comparison_val_grid.png (Val réel / 20 / 60 / 100 kimg, 6 classes, ψ=0,7)", 8)
    add_picture_fit(s8, ROOT / "reports/transfer_t4/val_eval_20_60_100kimg/comparison_val_grid.png", 0.38, 1.05, 12.57, 4.45)
    add_card(s8, 0.45, 5.62, 6.08, 1.38, [
        {"text": "Progrès visuels observés (constats, non mesures)", "size": 12.5, "bold": True, "color": C_DARK, "space_after": 3},
        {"text": "20 kimg : visages FFHQ teintés de vert → 60 kimg : vraies feuilles de tomate.", "size": 10.8, "bullet": True, "space_after": 2},
        {"text": "100 kimg : Healthy plus net, Early_Blight & Septoria avec motifs lésionnels, début de zones brunes sur Late_Blight.", "size": 10.8, "bullet": True, "space_after": 0},
    ], fill=C_SOFT_GREEN, border=C_PRIMARY, rounded=True)
    add_card(s8, 6.80, 5.62, 6.08, 1.38, [
        {"text": "Conditionnement faible & artefacts persistants", "size": 12.5, "bold": True, "color": C_RED, "space_after": 3},
        {"text": "Bacterial_Spot et Leaf_Mold restent visuellement proches de feuilles saines.", "size": 10.8, "bullet": True, "space_after": 2},
        {"text": "Bords noirs, ombres dures et contours trop symétriques ; aucune classe validée par un classifieur indépendant.", "size": 10.8, "bullet": True, "color": C_RED, "bold": True, "space_after": 0},
    ], fill=C_RED_BG, border=C_RED, rounded=True)
    set_notes(s8, [
        "[Durée : 1 min 15 s — Intervenante : Kaoutar]",
        "Texte oral : Voici la grille comparative réelle obtenue sur val_256.zip : à gauche les vraies feuilles de validation, puis 20, 60 et 100 kimg pour les six maladies.",
        "La transition de domaine est frappante : à 20 kimg on reconnaît encore des visages humains verdis issus de FFHQ ; dès 60 kimg apparaissent des feuilles de tomate ; à 100 kimg les nervures s'affinent sur Healthy et des lésions se dessinent sur Early_Blight, Septoria et partiellement Late_Blight.",
        "Mais soyons lucides : Bacterial_Spot et Leaf_Mold ressemblent encore beaucoup à des feuilles saines, et des ombres/bords noirs persistent. Ce sont des observations visuelles uniquement : aucune classe n'est validée par un classifieur.",
    ])

    # ---- SLIDE 9: DISCUSSION ET LIMITES ----
    s9 = prs.slides.add_slide(blank)
    add_chrome(s9, "8. Discussion, difficultés résolues et limites", "Bilan critique des obstacles techniques, biais de données et volets non réalisés", 9)
    add_card(s9, 0.45, 1.15, 6.08, 5.80, [
        {"text": "Difficultés résolues & constats clés", "size": 16, "bold": True, "color": C_DARK, "space_after": 10},
        {"text": "Agrandissement 128→256 détecté (MAE 8,17/255) → réexport 256×256 natif SHA-256.", "size": 12.8, "bullet": True, "space_after": 9},
        {"text": "Broadcast silencieux D.b4.out bloqué par src/gan/transfer.py (15/15 tests).", "size": 12.8, "bullet": True, "space_after": 9},
        {"text": "PyTorch 2.14 sur Colab : 2 patchs isolés (custom_ops, misc) ; repli conv2d_gradfix (logs 47–93 Mo).", "size": 12.8, "bullet": True, "space_after": 9},
        {"text": "Reprises --resume : reset Adam et ADA p→0 mesuré dans stats.jsonl.", "size": 12.8, "bullet": True, "space_after": 9},
        {"text": "Exploratoire antérieur (LeafCNN 64², ancien pilote saturé) : Test PV 79,5 % (E1) vs 75,0 % (E3 10/cl.) ; PlantDoc 10,3–11,6 % (biais de fond) → Test & PlantDoc déjà consultés.", "size": 12.8, "bullet": True, "color": C_AMBER, "bold": True, "space_after": 0},
    ], fill=C_CARD, border=C_BORDER, rounded=True)
    add_card(s9, 6.80, 1.15, 6.08, 5.80, [
        {"text": "Limites & non réalisé sur le GAN 100 kimg", "size": 16, "bold": True, "color": C_RED, "space_after": 10},
        {"text": "Conditionnement faible sur plusieurs maladies ; le KID mesure le réalisme global, pas le diagnostic.", "size": 12.8, "bullet": True, "space_after": 9},
        {"text": "1 seule configuration (γ=1 imposé par le temps ; --gamma=10 non réalisé) et 1 seule seed (42).", "size": 12.8, "bullet": True, "space_after": 9},
        {"text": "Classifieur indépendant : non réalisé sur 100 kimg.", "size": 12.8, "bullet": True, "bold": True, "color": C_RED, "space_after": 9},
        {"text": "Test anti-copie (plus proche voisin Train) : non réalisé sur 100 kimg.", "size": 12.8, "bullet": True, "bold": True, "color": C_RED, "space_after": 9},
        {"text": "Class Coherence Loss (B) sur GPU : non réalisée (vérifiée CPU uniquement, rapport ×87,56).", "size": 12.8, "bullet": True, "bold": True, "color": C_RED, "space_after": 9},
        {"text": "Filtrage C et classification E3/E3-F (ratios 0,5 et 1) : non réalisés sur ce GAN.", "size": 12.8, "bullet": True, "bold": True, "color": C_RED, "space_after": 0},
    ], fill=C_RED_BG, border=C_RED, rounded=True)
    set_notes(s9, [
        "[Durée : 1 min 15 s — Intervenante : Kaoutar]",
        "Texte oral : À gauche, nous résumons les obstacles techniques surmontés : correction du 256 natif, blocage du broadcast dans le discriminateur, correctifs PyTorch 2.x et mise en évidence du biais de fond expliquant la chute de 79,5 % à 11 % sur PlantDoc lors des essais exploratoires sur l'ancien pilote.",
        "À droite, nous listons sans filtre ce qui n'est pas réalisé sur le modèle à 100 kimg : pas de --gamma=10, pas de classifieur indépendant, pas de test anti-copie vers Train, pas d'entraînement GPU de la Class Coherence Loss B, ni de filtrage C ou de classification E3 sur ces nouvelles images.",
        "C'est pourquoi nous ne concluons pas encore à un gain en classification.",
    ])

    # ---- SLIDE 10: CONCLUSION, PERSPECTIVES & GIT ----
    s10 = prs.slides.add_slide(blank)
    add_chrome(s10, "9. Conclusion, perspectives et dépôt Git reproductible", "Acquis consolidés, 4 priorités concrètes et organisation de la soutenance (10–12 min)", 10)
    add_card(s10, 0.45, 1.12, 6.20, 4.18, [
        {"text": "Conclusion", "size": 14.5, "bold": True, "color": C_DARK, "space_after": 4},
        {"text": "Chaîne de données assainie (0 fuite, 256 natif) et transfert strict FFHQ-256 fonctionnel sur Colab T4 (KID 0,2578 → 0,0232 à 100 kimg, écrêt. 0,17 %), mais utilité en classification encore non démontrée.", "size": 11.5, "color": C_TEXT, "space_after": 10},
        {"text": "4 perspectives prioritaires", "size": 14.5, "bold": True, "color": C_PRIMARY, "space_after": 5},
        {"text": "1. Comparer --gamma=10 et lancer 3 seeds (42, 123, 2024).", "size": 11.3, "bullet": True, "space_after": 4},
        {"text": "2. Auditer le 100 kimg : classifieur indépendant + test anti-copie Train.", "size": 11.3, "bullet": True, "space_after": 4},
        {"text": "3. Entraîner la Class Coherence Loss (B) sur GPU puis appliquer le filtrage C.", "size": 11.3, "bullet": True, "space_after": 4},
        {"text": "4. Évaluer E1/E2/E3/E3-F (ratios 0,5 et 1) avec un backbone 224–256 px.", "size": 11.3, "bullet": True, "space_after": 0},
    ], fill=C_CARD, border=C_BORDER, rounded=True)
    add_card(s10, 6.88, 1.12, 6.00, 4.18, [
        {"text": "Dépôt Git & livrables vérifiés", "size": 14.5, "bold": True, "color": C_DARK, "space_after": 6},
        {"text": "3 branches isolées (data-preprocessing, stylegan-training, evaluation-filtering) + 15/15 tests pytest verts.", "size": 11.3, "bullet": True, "space_after": 5},
        {"text": ".gitignore strict : aucune donnée, .zip, .pkl ni log lourd versionné ; src/data/ reste versionné ; third_party/ intact.", "size": 11.3, "bullet": True, "space_after": 5},
        {"text": "Rapport FR (reports/latex/rapport.tex) & Article IEEE EN (reports/ieee/article_ieee.tex).", "size": 11.3, "bullet": True, "space_after": 5},
        {"text": "Notebook Colab propre (notebooks/colab_stylegan2_transfer_t4.ipynb) & traces reports/transfer_t4/.", "size": 11.3, "bullet": True, "space_after": 5},
        {"text": "README.md & reports/dataset_before_after.md synchronisés.", "size": 11.3, "bullet": True, "space_after": 0},
    ], fill=C_SOFT_GREEN, border=C_PRIMARY, rounded=True)
    add_table(
        s10, 0.45, 5.45, 12.43, 1.52,
        ["Intervenante", "Diapos", "Thème présenté", "Durée cible"],
        [
            ["Nawal", "1 – 3", "Contexte, problématique, audit données et 256×256 natif", "~3 min 00 s"],
            ["Hajar", "4 – 7", "État de l'art, pipeline/tailles, Colab T4, courbes et KID 100 kimg", "~4 min 45 s"],
            ["Kaoutar", "8 – 10", "Grille d'images, discussion/limites, conclusion et dépôt Git (Total ~11 min 15 s)", "~3 min 30 s"],
        ],
        col_widths=[1.9, 1.2, 7.23, 2.1],
        font_size=10.2,
    )
    set_notes(s10, [
        "[Durée : 1 min — Intervenante : Kaoutar — Total oral : ~11 min 15 s puis questions]",
        "Texte oral : En conclusion, nous livrons un dépôt Git propre, vérifié par 15 tests unitaires, qui résout les défauts majeurs de données et de saturation du pilote initial et fournit tous les scripts, logs et livrables (rapport FR, article IEEE EN, notebook Colab).",
        "Les quatre suites immédiates sont la comparaison gamma=10 multi-seeds, l'audit classifieur/anti-copie du modèle 100 kimg, l'entraînement GPU de l'amélioration B avec filtrage C, puis l'évaluation aval aux ratios 0,5 et 1. Merci de votre attention, nous sommes prêtes pour vos questions.",
        "---",
        "=== 7 QUESTIONS PROBABLES & RÉPONSES HONNÊTES ===",
        "Q1. Pourquoi avoir retenu --gamma=1 et non --gamma=10 ?",
        "R1. Uniquement par contrainte de temps sur Colab T4 (~76,4 s/kimg, 2 h 15 pour 100 kimg). L'essai --gamma=10 n'a pas été exécuté ; gamma=1 (défaut paper256) a été imposé par le budget et non choisi par comparaison sur Val.",
        "Q2. Le conditionnement par classe fonctionne-t-il vraiment à 100 kimg ?",
        "R2. Non, pas de manière démontrée. Early_Blight, Septoria et Healthy progressent visuellement, mais Bacterial_Spot et Leaf_Mold restent proches de feuilles saines et aucun classifieur indépendant n'a noté ces images.",
        "Q3. Pourquoi privilégier le KID alors que comparison_val.json contient aussi un FID ?",
        "R3. Sur 450 images de validation, le FID souffre d'un biais positif d'échantillon fini ; le KID est non biaisé et reste notre critère principal. Nous rapportons néanmoins le FID Val enregistré dans le JSON (254,62 → 61,11 → 54,09) strictement à titre indicatif, et aucun fid50k_full n'a été calculé pendant l'entraînement (--metrics=none).",
        "Q4. Comment prouvez-vous l'absence de copie du jeu d'entraînement ?",
        "R4. Sur le nouveau modèle à 100 kimg, ce n'est pas encore prouvé : le test de plus proche voisin Train (Inception/LPIPS/pHash) n'a été fait que sur l'ancien pilote. C'est une priorité avant toute utilisation en augmentation.",
        "Q5. Quelle a été la consommation GPU et l'impact des reprises ?",
        "R5. D'après stats.jsonl, le pic initial (tick 0) est de 9,14 Go puis le régime établi est de 4,79–4,91 Go grâce au FP16 sur 32²–256². Chaque reprise remet Adam et ADA p à zéro, causant un pic temporaire de r_t (0,83 puis 0,94) avant stabilisation vers ~0,65.",
        "Q6. Le gain de 60 à 100 kimg (0,0285 → 0,0232) est-il significatif ?",
        "R6. Non démontré : la baisse est légère, les écarts-types sous-échantillonnés se chevauchent partiellement (0,0286±0,0032 vs 0,0232±0,0033) et nous n'avons entraîné qu'une seule graine (seed 42).",
        "Q7. Pourquoi les partitions Test et PlantDoc ne sont-elles plus vierges ?",
        "R7. Parce qu'elles ont déjà été évaluées lors des expériences exploratoires LeafCNN avec l'ancien pilote saturé. Nous le documentons explicitement par honnêteté scientifique.",
    ])

    OUT_PPTX.parent.mkdir(parents=True, exist_ok=True)
    prs.save(str(OUT_PPTX))
    print(f"SAVED NATIVE PPTX: {OUT_PPTX} ({OUT_PPTX.stat().st_size:,} bytes) | {len(prs.slides)} slides")


if __name__ == "__main__":
    main()
