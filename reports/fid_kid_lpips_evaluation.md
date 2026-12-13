# Qualité d’image — FID, KID et LPIPS du pilote

Évaluation **exploratoire** sur CPU. Les deux lots du checkpoint A `000001` comprennent les mêmes dix latents pour chacune des six classes, à ψ 0,7 et bruit constant. La référence est un tirage Train équilibré de **60 PNG RGB 256 × 256**, seed 42, dans le ZIP reconstruit vérifié. Le contrôle réel–réel utilise une seconde référence disjointe, seed 43. Aucun fichier Test ou PlantDoc n’entre dans ces calculs.

| Lot comparé à Train | FID (60 contre 60) | KID non biaisé | LPIPS intra-classe moyen | Pixels PNG à au moins un extrême |
|---|---:|---:|---:|---:|
| Train disjoint | 78,0301 | −0,001639 | — | — |
| A, G | 455,8410 | 0,606465 | 0,248617 | 1,228 % |
| A, G_ema | 419,9166 | 0,524900 | 0,420955 | 82,485 % |

La LPIPS intra-classe du premier lot réel Train est **0,497851**. Pour chaque lot, les 45 paires non ordonnées par classe, soit 270, sont calculées avec LPIPS AlexNet v0.1 et des tenseurs RGB dans `[-1,1]`. Les moyennes de cette colonne ont le même poids par classe. Les écarts-types détaillés concernent les paires et ne sont pas des intervalles de confiance indépendants.

Le FID utilise les 2 048 features du détecteur Inception NVlabs et la covariance échantillonnale. La SVD de la matrice croisée centrée évalue la trace de racine des covariances même lorsque leur rang est limité. Le KID est le MMD² non biaisé sur tous les échantillons, avec noyau polynomial de degré 3 et exclusion des termes diagonaux. Une estimation KID négative est possible, comme dans le contrôle réel–réel. Ces valeurs sont distinctes de `fid50k_full` et ne se comparent qu’entre lots de ce protocole. [Détecteur et métriques NVlabs](https://github.com/NVlabs/stylegan2-ada-pytorch) · [LPIPS](https://github.com/richzhang/PerceptualSimilarity)

G_ema obtient un FID et un KID inférieurs à G sur ce tirage, malgré les forts aplats visibles et les extrêmes PNG. Ce résultat souligne que ces métriques ne suffisent pas à qualifier les symptômes. Une plus grande variation LPIPS peut inclure des variations artificielles de couleur. Le classement est descriptif, sur un seul pilote et un petit nombre d’images. Aucun checkpoint B entraîné n’est disponible pour mesurer B.

[Métriques, chemins et empreintes](../outputs/autonomous_completion/image_quality/metrics.json) · [Contrôle réel–réel et empreintes AlexNet](../outputs/autonomous_completion/image_quality/train_control.json) · [Graphique par classe](../outputs/autonomous_completion/image_quality/lpips.png) · [Grilles du pilote](../diagnostic_comparison/comparaison.png)
