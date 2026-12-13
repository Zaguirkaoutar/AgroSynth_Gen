# Colab — Préflight T4 et dry-run A

| Contrôle | Statut | Preuve |
|---|---|---|
| Accès Colab | PASS | Session Google déjà authentifiée. Aucun identifiant saisi. |
| Attribution T4 | PASS dans l’interface | Backend Google Compute Engine GPU connecté et barre d’état « T4 (Python 3) ». |
| CUDA dans le processus, extensions et R1 + ADA | NOT TESTED | L’exécution de la cellule isolée a déclenché un avertissement Colab sur le notebook créé par un autre compte. L’avertissement attend une décision. Les anciennes sorties visibles ne sont pas des preuves pour cette session. |
| ZIP Train | PASS local | `archives/train_rebuilt.zip` vérifié. Drive et présence du ZIP côté Colab non testés. |
| Dry-run A 1 kimg | NOT TESTED | Préflight interrompu avant exécution. Aucun pilote réel. |

## B1 — Remplacé pour le nouveau run apparié A/B

L’entrée retenue est `C:/Users/Ce Pc/Desktop/AgroSynth_Gen/archives/train_rebuilt.zip`, SHA-256 `daed8b371595a638cf13e1f35ccfc91b3819d4b979481436b9b0c72760455cbb`. La provenance du ZIP historique exact reste non résolue.

## Empreintes recalculées

| Fichier sous `C:/Users/Ce Pc/Desktop/AgroSynth_Gen/outputs/classification_cpu_paired/` | SHA-256 |
|---|---|
| `E2_2024.pt` | `17b7bfbf94eb77adadcc053b4df5fd889b96cfD9c774fbf763c5ab8b71f6ff7f` |
| `E3_0.0666667_2024.pt` | `93f49f180878942728b77f635e55e794eaba4d306232dfeacadc61d45f8e43a1` |
