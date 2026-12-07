# AgroSynth Gen
**Synthèse de symptômes végétaux par StyleGAN2-ADA**

Projet d'IA générative visuelle pour générer des images synthétiques de feuilles de tomates malades et mesurer leur utilité pour la classification.

## Structure
- `configs/` : paramètres des expériences.
- `data/` : données brutes, intermédiaires, partitions et métadonnées.
- `notebooks/` : exploration et expérimentations.
- `src/` : code Python organisé par responsabilité.
- `scripts/` : points d'entrée pour préparer, entraîner, générer et évaluer.
- `outputs/` : images générées, checkpoints, métriques et figures.
- `reports/` : rapport scientifique et résultats.
- `docs/` : documentation et Data Card.

## Démarrage
1. Créer un environnement virtuel.
2. Installer les dépendances depuis `requirements.txt`.
3. Télécharger PlantVillage et placer les données dans `data/raw/plantvillage/`.
4. Préparer les partitions avec `scripts/prepare_data.py`.
5. Configurer les expériences dans `configs/`.
6. Exécuter les scripts d'entraînement et d'évaluation.

```bash
python -m venv .venv
# Windows
.venv\Scripts\activate
# Linux / macOS
source .venv/bin/activate
pip install -r requirements.txt
```

## Expériences
- **A** : StyleGAN2-ADA conditionnel de référence.
- **B** : A + cohérence de classe via un classifieur auxiliaire gelé.
- **C** : B + filtrage par confiance et distance au plus proche voisin.

## Baseline A

La machine Windows de développement utilise Python 3.12.10 et dispose d'une
AMD Radeon RX 640 et d'un GPU Intel UHD. L'environnement local sert aux tests
CPU. Pour un hôte NVIDIA compatible avec CUDA 11.1 (par exemple une RTX 3090),
la configuration candidate est Linux 64 bits, Python 3.9, PyTorch 1.8.1 cu111,
toolkit CUDA 11.1 avec `nvcc`, compilateur C++ compatible et Ninja. Cette
version de PyTorch suit le chemin NVlabs des gradients du second ordre,
nécessaires à la régularisation R1 avec l'augmentation géométrique. Valider
la combinaison sur l'hôte cible avant de lancer l'entraînement.
Sous Windows avec un GPU NVIDIA, lancer depuis le terminal développeur 64 bits
d'une version de Visual Studio compatible avec le toolkit.
[Documentation NVlabs](https://github.com/NVlabs/stylegan2-ada-pytorch#requirements)
[Archives PyTorch](https://pytorch.org/get-started/previous-versions/#v181)

Depuis la racine, dans un environnement Python 3.9 activé, installer d'abord
la variante PyTorch compatible avec le GPU, puis les dépendances du projet.
`click`, `requests`, `psutil` et `scipy` servent au convertisseur, à l'entraînement
ou aux métriques NVlabs. Ninja sert à compiler ses extensions.

```bash
git clone https://github.com/NVlabs/stylegan2-ada-pytorch.git third_party/stylegan2-ada-pytorch
git -C third_party/stylegan2-ada-pytorch checkout d72cc7d041b42ec8e806021a205ed9349f87c6a4
python -m pip install torch==1.8.1+cu111 torchvision==0.9.1+cu111 -f https://download.pytorch.org/whl/torch_stable.html
python -m pip install "numpy<2" -r requirements.txt
python scripts/check_stylegan_env.py
```

Le diagnostic affiche les versions, teste un calcul CUDA, compile les deux
extensions NVlabs et vérifie un gradient du second ordre utilisé par ADA.
Il vérifie aussi que le générateur conditionnel produit un tenseur fini de
taille `1 × 3 × 256 × 256`. Avec `--cpu`, il vérifie les imports et le
mini-forward sur une installation PyTorch CPU.

### Préparation et entraînement

Fournir `data/splits/train.csv` avec `path,label,source,group_id` et
`configs/classes.yaml` avec la liste ordonnée des noms de classes, à la racine
du YAML ou sous la clé `classes`. Chaque chemin est absolu ou relatif à la
racine du projet et pointe sous `data/processed`. Les labels du CSV correspondent
aux noms du YAML, et la source attendue est `PlantVillage`.
Le convertisseur NVlabs produit un ZIP RGB à 256 × 256 avec recadrage centré.
Le dossier du ZIP contient aussi l'ordre des classes, les effectifs et les
empreintes du CSV et du ZIP. Pour préparer une version différente des données,
choisir un nouveau `dataset.bundle` dans le YAML.

```bash
python scripts/train_baseline_a.py --prepare-only
python scripts/train_baseline_a.py --dry-run --seed 42
python scripts/train_baseline_a.py --seed 42
python scripts/train_baseline_a.py --seed 123
python scripts/train_baseline_a.py --seed 2024
```

[La configuration Baseline A](configs/stylegan_baseline_a.yaml) utilise
`paper256`, ADA et le conditionnement par classe. Un lancement standard
initialise les poids à partir de zéro et entraîne sur Train. La configuration
initiale prévoit un GPU, un batch de 16, 1 000 kimg par seed et un snapshot tous
les dix ticks. Ajuster le batch à la mémoire disponible. Le FID compare les
sorties aux références Train et utilise le détecteur Inception téléchargé par
NVlabs. Configurer `metrics: []` pour lancer sans FID.

Chaque lancement écrit les logs et les snapshots sous
`checkpoints/baseline_a/seed-*/<run>/`. Le wrapper exporte les pertes et,
si disponible, le FID en CSV et PNG sous `reports/baseline_a/`. Pour réexporter
les journaux après une interruption, passer le dossier du run à `--export-only`.

Pour reprendre, passer un fichier `network-snapshot-*.pkl` local de confiance
à `--resume`. Conserver son `training_options.json` et le bundle du ZIP au
chemin utilisé lors du lancement. La reprise native NVlabs recharge les poids
de G, D et G EMA dans un nouveau segment. Elle redémarre l'optimiseur et le
compteur d'images, modifie le réglage initial de l'ADA et désactive le ramp-up
EMA. `training.kimg` est le budget du nouveau segment. Les courbes utilisent
le compteur propre à chaque segment.

### Génération

Passer le chemin du snapshot choisi à la commande suivante. Le script récupère
l'ordre des classes dans le bundle associé et utilise le générateur EMA, une
seed NumPy par latent et un bruit de synthèse fixe. Sans `--class`, toutes les
classes sont générées. L'option peut être répétée pour sélectionner des classes.
Pour comparer des checkpoints, choisir un dossier `generation.outdir` par
checkpoint afin de conserver les mêmes seeds.

```bash
python scripts/generate.py --checkpoint "$SNAPSHOT" --seeds 42 123 2024 --truncation 0.7
```

Les PNG sont écrits dans `data/synthetic/baseline_a/<classe>/seedNNNN.png`.
Les seeds et la truncation par défaut viennent du YAML.

## Règles expérimentales
- Le générateur et le classifieur auxiliaire utilisent uniquement les données `train`.
- Les seuils de filtrage sont déterminés sur `val`.
- Le jeu `test` reste réservé à l'évaluation finale.
- PlantDoc est externe : évaluation uniquement, sans entraînement ni adaptation.
- Comparer les trois conditions de classification avec le même protocole et au moins trois graines aléatoires.

## Données
Ne pas versionner les images ni les poids volumineux dans Git. Consulter `docs/DATA_CARD_TEMPLATE.md` et respecter les licences des datasets.

## Amélioration B et comparaison A/B

B réutilise le ZIP Train de A et garde les mêmes paramètres d'entraînement
(256 px, 1 000 kimg et seeds 42, 123, 2024). Le lanceur enregistre les paramètres
de la perte dans `training_options.json` et charge l’extension depuis `src/gan/`.

Préparer le ZIP une seule fois avec le lanceur A si nécessaire. Configurer ensuite
le module et le checkpoint auxiliaires livrés par Kaoutar dans
`configs/stylegan_improved_b.yaml`. Pour chaque seed d’entraînement, lancer A et B
depuis zéro et générer les deux jeux de PNG depuis les snapshots finaux appariés.

```powershell
python scripts/train_baseline_a.py --prepare-only
python scripts/train_improved_b.py --dry-run --seed 42
python scripts/train_improved_b.py --seed 42
python scripts/generate.py --config configs/stylegan_baseline_a.yaml --checkpoint CHEMIN_SNAPSHOT_A
python scripts/generate.py --config configs/stylegan_improved_b.yaml --checkpoint CHEMIN_SNAPSHOT_B
python scripts/compare_stylegan_ab.py --run-a DOSSIER_RUN_A --run-b DOSSIER_RUN_B --output reports/comparaison_ab/42
```

Les PNG B sont écrits dans `data/synthetic/improved_b/<classe>/seedNNNN.png`.
Pour comparer plusieurs seeds d’entraînement, utiliser un dossier de génération
A et B distinct par paire de runs et passer leurs configurations à la comparaison.
`reconnaissance.csv` donne les effectifs et taux top-1 globaux et par classe.
`exemples.png` montre le premier latent configuré pour chaque classe, côte à côte.
`courbes_ab.png` juxtapose les pertes, et les sous-dossiers contiennent les exports
par run, avec le FID sur Train si disponible. Le taux mesure l’accord avec le
classificateur auxiliaire utilisé par B.

### Contrat et hypothèses du classificateur

`load_classifier(checkpoint)` retourne un module PyTorch dont les paramètres sont
gelés et qui passe en mode évaluation. `predict_proba`, méthode du module ou fonction
du paquet, reçoit un tenseur float32 RGB NCHW sur le même appareil. Les sorties
doivent être des probabilités dans l’ordre de `configs/classes.yaml`. Si la fonction
est exposée au niveau du paquet, elle doit utiliser l’instance retournée par le
chargement. Le checkpoint doit avoir été entraîné uniquement sur Train.

Le prétraitement convertit les sorties GAN de [-1, 1] vers [0, 1] avec écrêtage,
redimensionne en bilinéaire et applique la moyenne et l’écart-type par canal.
Le format 224 × 224 et les statistiques ImageNet sont provisoires et doivent
correspondre au prétraitement de Kaoutar. Si l’API normalise déjà les tenseurs,
configurer une moyenne nulle et un écart-type unitaire. Le chemin d’entraînement
reste dans PyTorch et exige une prédiction différentiable, sans conversion vers
PIL ou NumPy, ni `detach`, `no_grad` ou `inference_mode` dans le classificateur.

Le générateur reçoit la NLL de la classe demandée, équivalente à l’entropie
croisée des probabilités, avec un plancher de 1e-8 avant le logarithme.
Le coefficient initial de 0,1 est configurable. Les logs conservent la perte
adversariale et ajoutent les valeurs de cohérence et de perte totale.
Le premier backward vérifie la connexion de la perte aux images générées.
Une perte totale non finie arrête B. Pour vérifier la stabilité du run réel,
lire `stabilite.csv`, contrôler que les deux runs atteignent le budget prévu
et examiner les trajectoires adversariales et le FID disponible.

Validation locale actuelle. Les tests existants passent. Le test du gradient
est ignoré par pytest en l’absence de PyTorch. Le ZIP Train, le classificateur
auxiliaire et les snapshots A/B sont absents du workspace. La génération,
les mesures A/B et la stabilité à 1 000 kimg restent à vérifier.
