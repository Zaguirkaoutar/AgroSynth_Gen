# Validation statistique

Le nouvel export, sans réentraînement ni sélection, reproduit **à l’octet** le JSON de métriques et les 12 540 lignes de prédiction historiques. L’audit indépendant précédent avait réinféré les 12 checkpoints, vérifié toutes les étiquettes et confirmé les matrices et IC à partir du CSV.

| Comparaison Test PlantVillage vs E1 | Écart de F1 macro, points | IC bootstrap apparié à 95 % |
|---|---:|---:|
| E2 | −2,72 | [−5,19 ; −0,36] |
| E3, 5/classe | −0,15 | [−2,48 ; +2,34] |
| E3, 10/classe | −4,46 | [−6,95 ; −2,07] |

Les IC utilisent 1 000 rééchantillonnages de groupes appariés et sont conditionnels aux checkpoints. L’écart-type entre les seeds 42, 123 et 2024 est distinct de l’incertitude d’échantillonnage. L’expérience E3 à dix images perd du F1 sur les trois seeds, mais la causalité entre qualité synthétique et écart ne peut être isolée. À budget fixe, le nombre d’expositions aux exemples réels change aussi. Les IC descriptifs ne sont pas ajustés pour des comparaisons multiples et aucun seuil de décision confirmatoire n’a été appliqué après coup.

E3-F a été ajouté au lanceur comme condition explicite. Son quota, ses images et son appariement avec E3 sont contrôlés avant le premier entraînement et avant tout accès aux scores Test. Le lot réellement disponible échoue sur la couverture. Aucune ligne E3-F n’est ajoutée aux comparaisons. [Audit critique](critical_scientific_audit.md) · [Nouvelle reproduction](../outputs/autonomous_completion/classification_replay/)
