# AgroSynth — préparation à la validation scientifique

## Clôture de la mission autonome

- **DONE.** L’état de départ a été enregistré par 3 100 empreintes. Le contrôle final confirme les empreintes des **3 017 fichiers protégés**, dont les checkpoints historiques et le manifeste Train `15aaa4721608607805837f3d0856dcc4bb1a730bd754d696619a9ddde70285d6`. [Instantané](../outputs/autonomous_completion/baseline_snapshot.json) · [Vérification](../outputs/autonomous_completion/preservation_check.json)
- **DONE.** Les 2 397 PNG ont été réaudités et reproduits pixel par pixel depuis les deux archives publiques retrouvées, avec le recadrage Lanczos historique sans rotation EXIF. Le ZIP Train exact du pilote reste non identifié. [Données](data_validation.md)
- **DONE.** Douze tests passent. Les nouvelles pièces passent Ruff (imports dynamiques volontairement exclus pour E402), `pip check` et `git diff --check`. Les 12 540 prédictions et leur JSON sont reproduits à l’octet. [Statistiques](statistical_validation.md)
- **DONE.** Pilote A évalué par FID/KID/LPIPS à petit effectif. Deux copies A testées avec la perte B et un pas Adam CPU isolé. Les dry-runs appariés conservent 1 000 kimg. [Qualité](fid_kid_lpips_evaluation.md) · [A/B](gan_ab_comparison.md)
- **BLOCKED.** Le filtre renforcé conserve 0/60 images de G_ema et 3/60 de G. Le lanceur E3-F s’arrête avant entraînement faute de cinq acceptations dans chacune des classes. [Filtrage](filtering_c_evaluation.md)
- **BLOCKED.** La comparaison complète A/B et les métriques de B nécessitent un runtime CUDA autorisé et des checkpoints B réellement entraînés. Le pilote et les expériences CPU autorisent un dossier académique exploratoire. La validation confirmatoire reste ouverte. [Guide](reproducibility_guide.md)

Les sections suivantes conservent les états des missions précédentes.

## Contrôle final des trois rôles

- **Données.** Les manifestes `data/splits/val.csv` et `data/splits/test.csv` complètent le contrat de `agent.md`. Chaque export contient les 450 affectations déjà auditées et des chemins relatifs au dépôt. Le manifeste Train existant a été conservé.
- **GAN.** Le pilote A historique et les validations CPU sont disponibles. Sur une entrée Bacterial Spot (seed 42, ψ 0,7), le vrai auxiliaire transmet un gradient fini et non nul jusqu’aux 192 valeurs des poids ToRGB du bloc 256 de `G` au snapshot `000001` (RMS 0,02364), sans pas d’optimiseur. La comparaison A/B au budget complet requiert un runtime CUDA validé et une autorisation d’entraînement long.
- **Classification et filtrage.** Les douze modèles, les résultats Test et PlantDoc et les 12 540 prédictions reproduites sont conservés. Le contrôle préalable confirme que le lot C contient 11 acceptations réparties sur trois classes. Un quota équilibré de cinq images manque de 21 acceptations et celui de dix en manque de 49.

Depuis la racine, `python -B scripts/check_validation_readiness.py --filtered outputs/filter_c_pilot` vérifie les manifestes audités, la cohérence des acceptations et les quotas de la configuration. Le code de retour 2 signifie que la couverture synthétique est insuffisante. La suite locale repasse avec 9 tests.

## Mission multi-rôles — état courant

- **DONE.** Audit des 2 397 PNG et export des quatre manifestes. Aucun chevauchement de groupe, pixels ou pHash détecté entre partitions. Une paire PlantDoc avec labels contradictoires a été exclue de l’évaluation. [Données](data_validation.md)
- **DONE.** Six PNG A régénérés en CPU et vérifiés par répétition. LeafCNN auxiliaire réel entraîné sur Train, sélection Val et gradient fini vers les vraies sorties GAN. Filtre C exécuté, 11/60 acceptés. [A](baseline_a_evaluation.md) · [B](improved_b_evaluation.md) · [C](filtering_c_evaluation.md)
- **DONE, exploratoire.** E1, E2 et E3 à deux quotas, sur trois seeds. Test PlantVillage 450 et PlantDoc 595, intervalles et matrices disponibles. L’export initial du CSV avait seulement la dernière seed de chaque condition. Il a été régénéré dans un nouveau dossier, sans modifier les checkpoints. [Résultats](final_scientific_report.md)
- **DONE.** Neuf tests pytest, `pip check`, dry-run B et contrôle réel de cohérence CPU. Aucun entraînement GAN, commit ou push.
- **BLOCKED.** Le corpus brut et le ZIP Train historique exact restent indisponibles dans les fichiers inspectés. Pas de CUDA sur la machine locale.
- **NOT TESTED.** Runs GAN A/B appariés au budget scientifique, FP16 natif T4, FID/KID/LPIPS et E3 filtrée équilibrée.

Le bilan ci-dessous correspond à la mission précédente et conserve les mesures et blocages observés à cette date.

## Réalisé et vérifié pendant cette mission

| Statut | Vérification | Résultat |
|---|---|---|
| DONE | Suite existante, puis suite avec le test de non-écrasement | 5 tests réussis avant la correction. 6 réussis après. `pip check` sans conflit. |
| DONE | Dry-runs A et B, seed 42, configurations appariées | Retours 0. Chargeur NVlabs : 900 images, résolution 256, conditionnement actif. Le dry-run de B ne charge pas le classificateur. |
| DONE | Mini-forward conditionnel CPU | Tensor de sortie valide, Python 3.12.10 et PyTorch 2.15.0+cpu. |
| DONE | Snapshots A et répétabilité | SHA-256 de `000000` et `000001` confirmés. Sur les deux snapshots, deux inférences G_ema CPU FP32 identiques pour six classes, seed latente 42, troncature 0,7 et bruit constant. Écrêtage brut de ce sous-lot : 90,38 % et 88,50 %. Les mesures historiques à 60 images utilisent davantage de latents. |
| DONE | Artefacts déjà présents | Les nouveaux exports de courbes et comparaisons A/B refusent de réutiliser les destinations existantes. Le test de régression confirme la conservation des octets. La comparaison vérifie aussi davantage d’options appariées, dont EMA, ADA, batch GPU et reprise. |
| DONE | Disque | 1 732 fichiers du cache pip purgés après accord. Environ 3,21 Go libres après l’opération. [Inventaire détaillé](disk_audit.md). |

## Provenance des données

Le manifeste Train local correspond aux 900 lignes PlantVillage Train. Les métadonnées recensent aussi 450 Val, 450 Test et 597 PlantDoc externes. Aucun identifiant de groupe livré ni paire de pHash enregistrés à distance de Hamming ≤ 4 ne traverse une séparation PlantVillage. Les images brutes et la déduplication sur huit orientations restent à reproduire indépendamment.

| ZIP | SHA-256 | Statut |
|---|---|---|
| Train du pilote T4 | `ff4e29ec7638c230b63137e6646ed416faa0cdee57abd541c5438835bd0ebc60` | BLOCKED. Valeur du manifeste historique, fichier exact introuvable parmi les archives accessibles. |
| Train imbriqué dans `AgroSynth_Gen_Colab.zip` | `0af8f19ce0869305c1449e56ad7bd77a93d1ea297d9ebacac17d284c50e0cdf6` | DONE. Empreinte calculée sur les octets imbriqués. |
| Train reconstruit | `daed8b371595a638cf13e1f35ccfc91b3819d4b979481436b9b0c72760455cbb` | DONE. Empreinte calculée sur le fichier local. |

Le CRC des deux ZIP accessibles est valide. La comparaison indépendante du ZIP, par hash des pixels décodés avec label, format et dimensions, correspond pour **900 images sur 900**. Chaque archive contient 150 PNG RGB 256 × 256 pour chacun des six labels. Le SHA-256 du CSV et l’ordre des classes sont communs aux trois manifestes. L’égalité des pixels ne s’applique qu’aux deux ZIP ouverts. Les deux copies du ZIP de résultats T4 sont identiques et ne contiennent pas le ZIP Train. Le chemin `data/stylegan/baseline_a` reste inaccessible sur Windows.

## Résultats historiques et validations ouvertes

- **Historique A.** Le pilote T4 a traité 1,008 kimg, seed 42, batch 16, avec deux snapshots, six PNG et des courbes de perte. Aucun FID. Les audits précédents documentent l’écrêtage dans G_ema et le retard compatible avec l’EMA, avec un biais initial rouge–vert et une qualité visuelle insuffisante. La validation à budget adapté reste **NOT TESTED**.
- **B.** Depuis la validation B3, `src.classifier` et le vrai checkpoint LeafCNN `outputs/classification_cpu_paired/E1_42.pt` sont vérifiés sur CPU avec l’ordre des six classes, le prétraitement RGB 64 × 64 et un gradient jusqu’à ToRGB, tandis que la validation GPU reste **NOT TESTED**. [Preuve B3](classifier_b_readiness.md)
- **T4.** Les seuls GPU détectés localement sont AMD et Intel, avec PyTorch CPU. La comparaison FP32/native FP16 sur T4 est **NOT TESTED**. Les commandes figurent dans le protocole.
- **Science.** A/B/C, E1/E2/E3, FID/KID, LPIPS, mémorisation et résultats sur PlantDoc restent **NOT TESTED**. [Protocole scientifique](validation_plan.md).

## Dépendances et prochaines actions

| Responsable | Statut et prochain livrable |
|---|---|
| Nawal | BLOCKED pour la reproduction depuis les sources. Fournir le script ou notebook, valider les CSV Val/Test et la traçabilité de la Data Card. |
| Kaoutar | BLOCKED pour la validation B et la chaîne finale. Fournir le classificateur, le checkpoint, son ordre des classes et son prétraitement. Livrer C, les contrôles de mémorisation et E1/E2/E3 avec deux proportions synthétiques et l’évaluation externe. |
| Hajar | BLOCKED pour l’identité historique du ZIP. Retrouver une archive avec le SHA-256 attendu, puis exécuter les contrôles GPU courts du protocole. Un entraînement long nécessite une autorisation. |

Fichiers inspectés : `agent.md`, README, audit initial, Data Card, YAML, lanceurs A/B, génération, comparaison, courbes, `src/gan/`, tests, documentation Colab, manifestes, ZIP et artefacts du pilote. Fichiers modifiés : README, ce rapport, `src/gan/curves.py`, `scripts/compare_stylegan_ab.py` et `tests/test_gan_integration.py`. Nouveaux fichiers : protocole et inventaire disque. `git diff --check` passe. Aucun outil PEP8 dédié n’était installé. Aucun entraînement, commit ou push. Partitions, checkpoints, archives et NVlabs ont été préservés.
