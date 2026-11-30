# Data Card - AgroSynth Gen

- Sources : PlantVillage (Kaggle, emmarex/plantdisease), PlantDoc (GitHub, pratikkayal)
- Résolution : 128x128, PNG RGB uint8 (normalisation faite au chargement)
- Seed du split : 42
- Déduplication : pHash 64 bits sur 8 orientations, seuil Hamming <= 4, 1 image gardée par groupe
- Split par classe : Train 150 / Val 75 / Test 75
- PlantDoc : test externe uniquement (jamais pour entraîner ni choisir les paramètres)
- Licences : à compléter après vérification des pages des deux datasets

| Classe | PV brut | Corrompues | Après dédup | Train | Val | Test | PlantDoc (après dédup) |
|---|---|---|---|---|---|---|---|
| Tomato_Bacterial_Spot | 2127 | 0 | 2116 | 150 | 75 | 75 | 107 |
| Tomato_Early_Blight | 1000 | 0 | 1000 | 150 | 75 | 75 | 84 |
| Tomato_Healthy | 1591 | 0 | 1578 | 150 | 75 | 75 | 63 |
| Tomato_Late_Blight | 1909 | 0 | 1900 | 150 | 75 | 75 | 107 |
| Tomato_Leaf_Mold | 952 | 0 | 951 | 150 | 75 | 75 | 91 |
| Tomato_Septoria_Leaf_Spot | 1771 | 0 | 1771 | 150 | 75 | 75 | 145 |