# Inventaire disque Windows

Volumes visibles : `C:\` et le lecteur logique `Temp:` qui pointe sur le même volume. Espace libre affiché : 0 octet au début, puis 1 668 341 760 avant le nettoyage autorisé et 3 214 065 664 juste après. Les tailles ci-dessous sont les sommes logiques des fichiers accessibles, en octets, et peuvent inclure des sous-ensembles d’autres lignes.

Pour les lignes avec un chemin relatif, **Temp** désigne `C:\Users\Ce Pc\AppData\Local\Temp` et **Dépôt** `C:\Users\Ce Pc\Desktop\AgroSynth_Gen`.

| Emplacement | Octets observés | Utilité, régénération et risque |
|---|---:|---|
| `C:\Users\Ce Pc\AppData\Local\pip\Cache` | 1 542 061 535 avant purge, cache HTTP à 0 après purge | Téléchargements pip régénérables avec le réseau. Une purge ne désinstalle pas les paquets. Purge de 1 732 fichiers exécutée avec accord explicite. |
| Temp | 2 868 375 359 lisibles, 36 erreurs d’accès | Contient des fichiers tiers actifs et des archives scientifiques. Régénération variable, risque élevé en bloc. Conserver. |
| Temp `agrosynth-tests-2886f5cbd61449c4bb6f8200ad1f3ac2` | 405 614 | Fixtures pytest, régénérables. Risque faible après vérification et accord. Conservées. |
| Temp `agrosynth-tests-59c7c3fb39f34224a8bf09d53ddb5f4a` | 398 724 | Fixtures pytest, régénérables. Risque faible après vérification et accord. Conservées. |
| Temp `agrosynth-tests-64f0f83baf354f9193665f3d5a21e265` | 405 614 | Fixtures pytest, régénérables. Risque faible après vérification et accord. Conservées. |
| Temp `agrosynth-recheck-badeb6b42cb740b3a5be2caa0b822962` | 405 628 | Fixtures de la relance initiale, régénérables. Risque faible après vérification et accord. Conservées. |
| Dépôt `.pytest_cache` et Temp `pytest-of-Ce Pc` | Inconnu, accès refusé | Cache et répertoires pytest en principe régénérables. Contenu inaccessible. Conserver. |
| Dépôt `scripts/__pycache__` | 38 012, 12 fichiers .pyc | Bytecode Python régénérable à l’import. Risque faible, gain faible. Conservé. |
| Dépôt `src/gan/__pycache__` | 23 150, 5 fichiers .pyc | Idem. Conservé. |
| Dépôt `src/__pycache__` | 149, 1 fichier .pyc | Idem. Conservé. |
| Dépôt `tests/__pycache__` | 15 575, 3 fichiers .pyc | Idem. Conservé. |
| `C:\Users\Ce Pc\.cache\torch\hub` et `C:\Users\Ce Pc\AppData\Local\torch_extensions\torch_extensions\Cache` | Absents | Emplacements déclarés par PyTorch pour modèles et extensions. |
| Temp `agrosynth-validation-krjrc3hm` | 177 472 766 | Bundle de contrôle, paramètres, dry-runs et courbes exportées. Le détail comprend `train_bundle/train.zip` (177 427 034), `dry_a.log` (2 578), `dry_b.log` (2 980), `losses.csv` (223) et `losses.png` (37 627). Conserver pour la provenance et la reproduction. |
| Temp `agrosynth-baseline-a-ti2v69_q` | 722 779 023 | Artefacts extraits du pilote, checkpoints et logs. Risque élevé, conserver. |
| Temp `AgroSynth_Colab_elhv5o6n/AgroSynth_Gen_Colab.zip` | 178 645 138 | Archive Colab avec un bundle Train vérifié. Risque élevé, conserver. |
| Temp `agrosynth-input-2uhtpmwv/AgroSynth_Colab.zip` | 27 474 398 | Archive d’entrée Colab. Conserver. |
| Temp `agrosynth-pdf-bfb44afe-7ffa-4208-a7de-383ee59ddfc1` et `agrosynth-pdf-render` | 4 082 866 et 242 338 874 | Anciens fichiers intermédiaires PDF. Source et régénération à confirmer avant toute décision. Conservés. |
| Dépôt `diagnostic_checkpoint_evolution`, `diagnostic_comparison`, `diagnostic_truncation` | 16 892 023, 8 652 148 et 10 997 454 | Résultats expérimentaux à préserver. |
| `C:\Users\Ce Pc\Downloads\AgroSynth_Baseline_A_seed42_T4.zip` et la copie `AgroSynth_Baseline_A_seed42_T4 (1).zip` dans le même dossier | 671 995 056 chacun | SHA-256 identiques, archives historiques protégées. Conservées. |

**DONE** pour l’inventaire accessible et la purge autorisée du cache pip. **NEEDS APPROVAL** pour toute autre suppression. Aucune suppression de dataset, archive, rapport expérimental ou checkpoint.

## Ressources de la mission multi-rôles

Environ 3,22 Go libres ont été relevés avant la fin des essais, avec 16 942 497 792 octets de RAM installée. Python 3.12.10 et PyTorch 2.15.0+cpu ont exécuté les essais courts. CUDA était indisponible. Aucun nettoyage ni entraînement GAN n’a été lancé dans cette mission.
