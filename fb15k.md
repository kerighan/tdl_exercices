# TD : Apprentissage de représentations d'entités et de relations avec TransE

**Objectif** : Implémenter et entraîner un modèle TransE sur le dataset FB15k-237, puis analyser les embeddings obtenus.

---

## 1. Introduction théorique

### 1.1. Qu'est-ce que TransE ?
TransE est un modèle d'embedding pour les graphes de connaissances (KG, Knowledge Graphs). Il modélise les relations comme des translations dans un espace vectoriel :
- Si `(h, r, t)` est un triplet vrai, alors `h + r ≈ t`.
- L'objectif est d'apprendre des embeddings pour les entités (`h`, `t`) et les relations (`r`) tels que cette propriété soit vérifiée pour les triplets vrais, et non vérifiée pour les triplets corrompus.

### 1.2. Fonction de perte
TransE utilise une fonction de perte basée sur la marge (margin-based loss) :
`L = max(0, γ + d(h + r, t) - d(h' + r, t'))`
où `(h, r, t)` est un triplet vrai, `(h', r, t')` un triplet corrompu, et `d` une distance (ici, la norme L2).

---

## 2. Préparation des données

### 2.1. Chargement du dataset
- Utilisez la bibliothèque `datasets` de Hugging Face pour charger le dataset `KGraph/FB15k-237`.
- Le dataset contient trois splits : `train`, `validation`, `test`. Nous utiliserons uniquement le split `train` pour ce TD.

### 2.2. Création d'un DataFrame Pandas
- Convertissez les triplets du split `train` en un DataFrame Pandas avec trois colonnes : `head`, `relation`, `tail`.
- Chargez le fichier `entity_id_to_label.json` pour mapper les identifiants des entités à leurs labels.

**Consigne** :
Écrivez le code pour charger le dataset et créer le DataFrame.

---

## 3. Prétraitement

### 3.1. Extraction des entités et relations uniques
- Extrayez la liste des entités et relations uniques à partir du DataFrame.
- Créez deux dictionnaires :
  - `entity_to_id` : mappe chaque entité à un identifiant unique.
  - `relation_to_id` : mappe chaque relation à un identifiant unique.

**Question** : D'après vous, pourquoi est-il nécessaire de mapper les entités et relations à des identifiants numériques ?

---

## 4. Initialisation des embeddings

### 4.1. Initialisation aléatoire
- Initialisez deux matrices d'embeddings (Tensorflow ou Pytorch) :
  - `embE` pour les entités, de taille `(n_entities, k)`.
  - `embR` pour les relations, de taille `(n_relations, k)`.
- Utilisez une initialisation uniforme dans l'intervalle `[-6/√k, 6/√k]`, où `k` est la dimension des embeddings (ex, `k=64`).

---

## 5. Fonction de corruption de triplets

### 5.1. Implémentation de `corrupt_triplet`
- Écrivez une fonction `corrupt_triplet` qui prend en entrée un triplet vrai `(h, r, t)` et retourne un triplet corrompu `(h', r, t')` ou `(h, r, t')` avec une probabilité de 50% pour chaque cas, tout en vous assurant que le triplet corrompu n'existe pas dans le dataset.

**Question** : D'après vous, pourquoi est-il important que le triplet corrompu n'existe pas dans le dataset ?

---

## 6. Boucle d'entraînement

### 6.1. Préparation du mini-batch
- À chaque époque, mélangez les triplets d'entraînement.
- Créez des mini-batchs de taille `batch_size=128` (ou moins selon votre machine)
- Pour chaque triplet vrai, générez un triplet corrompu.

### 6.2. Calcul de la perte et mise à jour des gradients
- Pour chaque triplet vrai et son correspondant corrompu :
  - Calculez les distances `d1 = ||h + r - t||` et `d2 = ||h' + r - t'||`.
  - Calculez la perte avec la formule donnée en 1.2.
- Utilisez l'optimiseur Adam pour mettre à jour les embeddings.

**Consigne** :
Implémentez la boucle d'entraînement (utilisez `GradientTape` pour Tensorflow)

### 6.3. Normalisation des embeddings
- Après chaque mise à jour des gradients, normalisez les embeddings des entités (pour éviter l'explosion des gradients).

**Question** : Pourquoi normalise-t-on les embeddings après (ou avant) chaque mise à jour ?

---

## 7. Sauvegarde des embeddings

### 7.1. Export des embeddings
- Après l'entraînement, exportez les embeddings des entités et des relations dans des fichiers NumPy et JSON :
  - `entity_embeddings.npy`
  - `relation_embeddings.npy`
  - `entity_to_vec.json` (entity_label -> vector)

---

## 8. Questions d'analyse

### 8.1. Interprétation des embeddings
- Chargez les embeddings sauvegardés et visualisez les embeddings des entités en 2D (via UMAP).

**Question** : Que pouvez-vous observer sur la distribution des embeddings ?
