# Phase 0 — Sécurisation des artefacts critiques

**DONE pour les trois copies et leurs empreintes. BLOCKED pour la lecture de `data/stylegan/baseline_a`.** Vérifications du 11 décembre 2026, à 13:04 UTC.

Les dossiers `C:/Users/Ce Pc/Desktop/AgroSynth_Gen/archives/` et `C:/Users/Ce Pc/Desktop/AgroSynth_Gen/checkpoints/` ont été créés. Les trois fichiers sont dans `archives/`, conformément à la demande. `checkpoints/` est vide. Les destinations ont été ouvertes en création exclusive. Les sources sont toujours à leurs emplacements d’origine.

## Intégrité des copies

| Source | Destination | Octets | SHA-256 source | SHA-256 copie |
|---|---|---:|---|---|
| `C:/Users/Ce Pc/AppData/Local/Temp/agrosynth-baseline-a-ti2v69_q/pilote/network-snapshot-000001.pkl` | `C:/Users/Ce Pc/Desktop/AgroSynth_Gen/archives/network-snapshot-000001.pkl` | 307 358 434 | `2ffe5c98cd412cdaba784dae1aaa0cb78c6377de9dec860c50f853dd8dafa97e` | `2ffe5c98cd412cdaba784dae1aaa0cb78c6377de9dec860c50f853dd8dafa97e` |
| `C:/Users/Ce Pc/AppData/Local/Temp/agrosynth-validation-krjrc3hm/train_bundle/train.zip` | `C:/Users/Ce Pc/Desktop/AgroSynth_Gen/archives/train_rebuilt.zip` | 177 427 034 | `daed8b371595a638cf13e1f35ccfc91b3819d4b979481436b9b0c72760455cbb` | `daed8b371595a638cf13e1f35ccfc91b3819d4b979481436b9b0c72760455cbb` |
| Entrée `AgroSynth_Gen/data/stylegan/baseline_a/train.zip` dans `C:/Users/Ce Pc/AppData/Local/Temp/AgroSynth_Colab_elhv5o6n/AgroSynth_Gen_Colab.zip` | `C:/Users/Ce Pc/Desktop/AgroSynth_Gen/archives/train_historical_candidate.zip` | 177 427 034 | `0af8f19ce0869305c1449e56ad7bd77a93d1ea297d9ebacac17d284c50e0cdf6` | `0af8f19ce0869305c1449e56ad7bd77a93d1ea297d9ebacac17d284c50e0cdf6` |

Le script de copie a calculé les empreintes avant et après par lecture en flux avec `hashlib.file_digest(..., "sha256")`. Pour le ZIP imbriqué, il a lu et copié l’entrée via `zipfile.ZipFile.open`. Les trois empreintes correspondent aux valeurs attendues. Le candidat reste différent du ZIP historique exact, dont l’empreinte attendue est `ff4e29ec7638c230b63137e6646ed416faa0cdee57abd541c5438835bd0ebc60`. L’identité des octets de la copie ne teste pas le chargement du modèle. Le snapshot n’a pas été désérialisé.

## Diagnostic d’accès Windows

Cible : `C:/Users/Ce Pc/Desktop/AgroSynth_Gen/data/stylegan/baseline_a`. Vérification sous le compte retourné par `whoami`, `desktop-9l3epkn\ce pc`.

| Commande | Résultat |
|---|---|
| `Get-Item -LiteralPath $p -Force` | `Attributes : Directory`. `LinkType` et `Target` vides. |
| `Test-Path -LiteralPath $p` | `True`. |
| `Get-ChildItem -LiteralPath (Split-Path $p) -Force` | Le parent liste `baseline_a` comme répertoire. |
| `Get-ChildItem -LiteralPath $p -Force` | `Access to the path ... is denied.` |
| `icacls $p` | `Accès refusé`, zéro fichier traité. |
| `Get-Acl -LiteralPath $p` | `Attempted to perform an unauthorized operation.` Le parent `data/stylegan` indique le propriétaire `DESKTOP-9L3EPKN\CodexSandboxOffline`. |

Le répertoire existe et aucun lien ou point de jonction n’a été détecté. Windows refuse la lecture du contenu et du descripteur de sécurité dans le contexte courant. La liste de contrôle d’accès de la cible et la règle précise restent inconnues. Pour les identifier, un compte disposant du droit de lecture du descripteur devra inspecter la cible. Aucun changement de propriétaire ni de permissions n’a été effectué.

## Espace et transferts envisageables

Les copies totalisent **662 212 502 octets**. Avant la copie, le contrôle a relevé **3 364 126 720 octets** libres. La mesure finale avec `[IO.DriveInfo]::new('C').AvailableFreeSpace` a renvoyé **2 700 967 936 octets**. L’espace était suffisant pour cette phase. Les copies restent sur le même volume physique que les sources.

Si un autre volume ou un stockage durable devient nécessaire, les trois fichiers de `archives/` listés ci-dessus sont transférables avec contrôle SHA-256 à destination. Les deux archives sources publiques de `C:/Users/Ce Pc/Desktop/AgroSynth_Gen/outputs/autonomous_completion/`, `raw_candidate_PlantVillage.zip` et `raw_candidate_PlantDoc.zip`, sont aussi des candidates après vérification des chemins utilisés par le protocole de reproduction. Aucun transfert supplémentaire n’a été effectué.

**Point d’arrêt : accord écrit requis avant la phase 1.**
