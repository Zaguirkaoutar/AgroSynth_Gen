# AgroSynth — rapport technique de clôture locale

L’état avant modification a été figé par **3 100 empreintes SHA-256** et un relevé Git. La chaîne locale réexécutée couvre les 2 397 PNG, le mini-forward NVlabs, la régénération CPU de six PNG et la reproduction des 12 540 prédictions. Les archives et résultats historiques ne sont pas remplacés par les nouvelles sorties.

| Volet | État et preuve |
|---|---|
| Données | Audit exécuté et 2 397 PNG reproduits depuis les deux archives publiques, sans rotation EXIF. Aucun chevauchement inter-partitions détecté avec les groupes, pixels et pHash à Hamming ≤ 4. Les deux labels contradictoires PlantDoc restent documentés. [Audit des données](data_validation.md) |
| GAN | Configurations appariées A/B prêtes, dry-runs au budget de 1 000 kimg et test CPU ciblé B. Aucun accès CUDA local et aucun run complet sur T4 dans cette mission. [Comparaison technique A/B](gan_ab_comparison.md) |
| Qualité | FID/KID/LPIPS calculés pour G et G_ema du pilote, avec contrôle réel–réel. Aucun checkpoint B entraîné. [Résultats et graphique](fid_kid_lpips_evaluation.md) |
| Filtrage | Variante stricte calibrée sur Val exécutée dans des dossiers neufs. E3-F prévalidée et refusée pour couverture insuffisante. [Filtrage](filtering_c_evaluation.md) |
| Classification | Résultats E1/E2/E3 reproduits à l’octet à partir des poids historiques. [Comparaison](classification_experiments.md) · [Statistiques](statistical_validation.md) · [PlantDoc](plantdoc_evaluation.md) |
| Protection | Le premier essai CPU B a détecté que NVlabs attend une instance `nn.Module` pour la synchronisation. Le test corrigé utilise des wrappers `nn.Module` en mémoire. Le code NVlabs et les checkpoints n’ont pas été modifiés. |

Le dépôt peut servir de **dossier académique exploratoire** si les résultats négatifs et les limites sont présentés explicitement. Une soumission affirmant une validation confirmatoire de B ou un bénéfice d’E3-F est prématurée. La [procédure reproductible](reproducibility_guide.md) distingue les contrôles locaux effectués des commandes réservées au runtime T4 autorisé.
