# B1 — Provenance de l’archive Train

**BLOCKED pour l’identité historique.** Aucune archive locale inspectée ne correspond à l’empreinte attendue `ff4e29ec7638c230b63137e6646ed416faa0cdee57abd541c5438835bd0ebc60`.

| Candidat local | SHA-256 | Contenu Train |
|---|---|---|
| `train.zip` reconstruit | `daed8b371595a638cf13e1f35ccfc91b3819d4b979481436b9b0c72760455cbb` | 900 images, référence du contrôle |
| `train.zip` imbriqué dans `AgroSynth_Gen_Colab.zip` | `0af8f19ce0869305c1449e56ad7bd77a93d1ea297d9ebacac17d284c50e0cdf6` | 900/900 images identiques à la référence |
| `AgroSynth_Gen_Colab.zip` | `39f12f1bb9561c94039497e5f4eb361dbd297e2a8d4ece0c7c731f884c9bab0e` | Contient le ZIP imbriqué ci-dessus |
| `AgroSynth_Colab.zip` | `a5ae340b11b5a873f2649efc351a30530f84d5ddbb2cfd89dec76561bc167fdc` | Aucun `train.zip` imbriqué |
| `AgroSynth_Baseline_A_seed42_T4.zip` et sa copie `(1)` | `c0a86be55f386c4a52e77b4afcbcd35cc0cb3471f76b2450416cdfb6ccc32962` | Aucun `train.zip` imbriqué |

Le contrôle a comparé les hashes des pixels décodés avec les labels, formats, modes et dimensions. Les 901 entrées décompressées, dont `dataset.json`, sont identiques octet par octet et dans le même ordre. Un contrôle antérieur consigne des horodatages ZIP différents pour les 901 entrées. [Inventaire et mesures](zip_train_provenance_hashes.json).

Dans Google Drive, le dossier `AgroSynth_Gen` affiche `AgroSynth_Colab.zip` et `AgroSynth_Baseline_A_seed42_T4.zip`. Aucun ZIP Train autonome n’apparaît dans ce dossier ni dans `outputs`. Les empreintes du tableau portent sur les copies locales, la version Drive n’a pas été hachée de nouveau. Aucun stockage éphémère Colab n’a été vérifié.

Pour les futurs runs, conserver le ZIP exact avec son SHA-256, l’empreinte du CSV source et un manifeste par image avec chemin, classe, dimensions, mode et SHA-256 des pixels décodés. Ce manifeste permettra de vérifier le contenu d’une reconstruction même quand l’empreinte ZIP diffère.
