# Phase 1 — Clarifications et diagnostics

## Colab

Je ne peux pas opérer Colab dans le cadre local convenu pour cette mission ; l’utilisateur exécute, je prépare et j’analyse. Je n’ai utilisé ni navigateur ni API Colab et n’ai ouvert aucun notebook, connecté aucun runtime ni monté de Drive. Le Drive vide et les quelque 15 Go disponibles sont une information fournie par l’utilisateur. Le quota et la disponibilité d’une T4 restent non vérifiés.

## Accès à `C:/Users/Ce Pc/Desktop/AgroSynth_Gen/data/stylegan/baseline_a`

| Test | Résultat | Hypothèse | Réparable ou non |
|---|---|---|---|
| `Get-Item -Force`, `Test-Path`, listing du parent | Répertoire présent, attributs `Directory` (16), aucun type de lien affiché | Le chemin existe. Les attributs visibles ne signalent ni lien ni placeholder | Aucune réparation sur cette base |
| `fsutil reparsepoint query` | Erreur 5, accès refusé | Inspection du reparse point bloquée. Une jonction cassée n’est pas établie | Refaire la lecture avec un compte habilité |
| `cmd /c dir /a` | Affiche l’en-tête du dossier puis « Fichier introuvable », sortie 1 | Aucun fichier visible via CMD. Ce résultat ne prouve pas que le dossier est vide | La commande ne contourne pas le blocage |
| `Get-ChildItem -Force`, `icacls` | Accès refusé | Le compte courant ne peut ni lister le contenu ni lire les ACL par ces commandes | Inspecter l’ACL avec un compte habilité avant de décider d’une correction |
| `Get-Acl -ErrorAction Stop` | « Attempted to perform an unauthorized operation. » HResult `-2147024891` (`0x80070005`) | Refus Windows confirmé. La règle effective et le propriétaire de la cible restent inconnus | Aucune ACL modifiée |
| OneDrive, Dropbox et attributs | OneDrive est référencé sous `C:/Users/Ce Pc/OneDrive`, mais le Bureau est `C:/Users/Ce Pc/Desktop`. Aucun processus OneDrive ou Dropbox observé. `attrib` ne signale pas d’attribut de fichier hors ligne | Aucun indice en faveur d’un placeholder de synchronisation | Pas de téléchargement ou de réhydratation tenté |
| Autre compte | Non testé. Le seul contexte vérifié est `desktop-9l3epkn\ce pc` | Impossible de comparer les droits effectifs sans un autre contexte autorisé | Lecture comparative possible avec un compte habilité |
| Antivirus | Security Center liste Windows Defender. `Get-MpThreatDetection` renvoie zéro enregistrement. Aucun processus Avast observé | Aucun indice de quarantaine dans l’historique visible. Une action ancienne hors historique reste inconnue | Aucune restauration ni modification antivirus |

**BLOCKED pour l’inspection du contenu.** Le refus d’accès est confirmé. Sa cause exacte ne peut pas être attribuée à une règle ACL précise, à une jonction ou à une quarantaine sur les seules preuves disponibles.

## Sources de référence des chiffres

| Chiffre | Source de référence | Périmètre |
|---|---|---|
| 80,13 % d’écrêtage | [Diagnostic 100 images par classe](diagnostic_baseline_a_100_par_classe/metrics.json) | 600 images G_ema. Le chiffre 88,50 % correspond à six images et un seul latent. |
| FID 382,39 | [Diagnostic 100 images par classe](diagnostic_baseline_a_100_par_classe/metrics.json) | Diagnostic sur le lot de 600 images G_ema et le Train reconstruit. |
| FID 419,92 | [JSON qualité du pilote](../outputs/autonomous_completion/image_quality/metrics.json) | FID exploratoire G_ema, 60 contre 60, avec environ 82,48 % de pixels PNG aux extrêmes. Ne valide pas la qualité des symptômes. |
| 79,49 %, 79,34 %, 75,03 % | [Résultats appariés E1 et E3](classification_experiments.md) | Macro-F1 Test PlantVillage, respectivement réel seul, 5 et 10 synthétiques par classe. Aucun gain descriptif pour E3. |
| PlantDoc 10,34–11,62 % | [Évaluation externe PlantDoc](plantdoc_evaluation.md) | Plage des moyennes macro-F1 des conditions appariées. |
| 11/60 | [Seuils du pilote C](../outputs/filter_c_pilot/thresholds.json) | Filtre historique sur G_ema, trois classes couvertes. |
| 0/60 | [Seuils du filtre renforcé G_ema](../outputs/autonomous_completion/filter_ema_quality/thresholds.json) | Garde qualité activée sur G_ema. |
| 3/60 | [Seuils du filtre renforcé G](../outputs/autonomous_completion/filter_g_quality/thresholds.json) | Même variante sur le lot G. |

`final_scientific_report.md`, `critical_scientific_audit.md`, `final_status.md`, `b3_result_review.md` et les rapports thématiques reprennent certains de ces chiffres en synthèse. La ligne B obsolète de [final_status.md](final_status.md) a été remplacée par une phrase reflétant la validation CPU du LeafCNN réel. Les autres passages historiques n’ont pas été révisés.

## Manifestes PlantDoc

Le manifeste de référence est `C:/Users/Ce Pc/Desktop/AgroSynth_Gen/outputs/data_audit_full/external.csv`. Une copie identique existe dans `C:/Users/Ce Pc/Desktop/AgroSynth_Gen/outputs/autonomous_completion/data_audit/external.csv`. Chacun contient **597 lignes de données** et le SHA-256 `8daedc2115e9da18123e257a10cff1432e2974e156efa25b6df19987750b664d`. Aucun `data/splits/plantdoc.csv` n’a été trouvé. Le fichier de correspondance avec la source brute joue un rôle distinct du manifeste de split.

## Taille et empreinte des ZIP

| Archive dans `C:/Users/Ce Pc/Desktop/AgroSynth_Gen/archives/` | Octets | SHA-256 mesuré |
|---|---:|---|
| `train_rebuilt.zip` | 177 427 034 | `daed8b371595a638cf13e1f35ccfc91b3819d4b979481436b9b0c72760455cbb` |
| `train_historical_candidate.zip` | 177 427 034 | `0af8f19ce0869305c1449e56ad7bd77a93d1ea297d9ebacac17d284c50e0cdf6` |

L’audit B1 avait comparé les 901 entrées décompressées, dont `dataset.json`. Elles étaient identiques et dans le même ordre, avec des horodatages ZIP différents. Ces métadonnées peuvent changer les octets et le SHA-256 sans changer la taille. Le ZIP historique exact reste à retrouver. [Audit B1](zip_train_provenance_audit.md)

**Point d’arrêt.** La phase 2 nécessite un accord écrit.
