# Journal de résolution

| Horodatage UTC | Étape | Statut | Preuve | Blocage résiduel |
|---|---|---|---|---|
| 2026-12-11 08:33 | B3 | DONE CPU | [Rapport](classifier_b_readiness.md), [gradient](classifier_b_readiness_gradient.json) | CUDA à valider |
| 2026-12-11 08:33 | B1 | BLOCKED | [Rapport](zip_train_provenance_audit.md), [hashes](zip_train_provenance_hashes.json) | Archive historique exacte introuvable dans le périmètre vérifié |
| 2026-12-11 08:33 | B2 | DONE local | [Rapport](t4_runtime_readiness.md), [dry-run](baseline_a_local_dry_run.log) | Validation T4 et mesure de débit à faire |
| 2026-12-11 12:36 | B3, revue scientifique | À corriger | [RMS total et grille inspectée](b3_result_review.md) | Le test établit la connexion CPU à ToRGB. La cause du facteur ×87,56, la direction du pas et les images exactes du forward restent indéterminées. |
| 2026-12-11 13:05 | Phase 0, copies et espace disque | DONE | [Sources, copies et SHA-256](phase0_urgency.md) | Trois copies contrôlées, 2 700 967 936 octets libres au relevé final. Les empreintes prouvent l’identité des copies. Le chargement du snapshot et l’identité du ZIP historique restent hors de cette preuve. |
| 2026-12-11 13:05 | Phase 0, accès au bundle local | BLOCKED | [Commandes et résultats Windows](phase0_urgency.md) | Le dossier existe. Windows refuse sa lecture et celle de son ACL. La règle précise reste à identifier par un compte habilité. Aucune permission modifiée. |
| 2026-12-11 13:15 | Phase 1, clarifications | DONE, accès local BLOCKED | [Diagnostic, sources et hashes](phase1_clarifications.md) | Deux manifestes PlantDoc identiques et deux ZIP de même taille à hashes distincts. L’ACL exacte reste inaccessible. Aucun runtime Colab vérifié. |
