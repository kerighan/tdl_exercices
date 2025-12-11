# **Exercice : Convolution spectrale et GCN sur le dataset Cora**

**Contexte** : On s’intéresse au dataset **Cora**, un graphe de citations scientifiques où chaque nœud représente un article, avec un vecteur de caractéristiques et un label de catégorie. L’objectif est de réaliser une **classification de nœuds** à l’aide d’un **Graph Convolutional Network (GCN)** basé sur la convolution spectrale.

---

## **1. Chargement et visualisation du graphe**

- Chargez les données suivantes :
  - `features` depuis `cora/features.npy` (matrice de taille `(n_nodes, n_features)`).
  - `labels` depuis `cora/labels.npy` (vecteur de taille `(n_nodes,)`).
  - le graphe `G` depuis `cora/G.gexf` (avec `networkx.read_gexf`).

- Affichez :
  - la forme de `features` et de `labels`,
  - le nombre de nœuds et d’arêtes de `G`.

- Visualisez le graphe `G` avec `nx.draw` (optionnellement en colorant les nœuds selon leurs labels).

- **Question** : Observez-vous de l’homophilie (les nœuds connectés ont-ils souvent le même label) ? Justifiez brièvement.

---

## **2. Construction de la matrice d’adjacence normalisée**

On souhaite construire la matrice de propagation normalisée utilisée dans le GCN :

\[
\tilde{A} = A + I,\quad
\tilde{D}_{ii} = \sum_j \tilde{A}_{ij},\quad
\hat{A} = \tilde{D}^{-1/2}\,\tilde{A}\,\tilde{D}^{-1/2}.
\]

1. **Indexation des nœuds**

   - Construisez un dictionnaire `node_to_id` qui associe à chaque nœud de `G` un entier entre `0` et `n_nodes - 1`.

2. **Construction de `\hat{A}` sous forme clairsemée**

   - Parcourez les nœuds du graphe et, pour chaque nœud `i` :
     - Calculez son degré `deg_i` dans `G` (sans self-loop).
     - Ajoutez une **self-loop** (arête `i -> i`) de manière à travailler avec `A + I`.
     - Pour chaque voisin `j` de `i`, calculez le coefficient
       \[
       \hat{A}_{ij} = (\deg_i^{+1} \deg_j^{+1})^{-1/2},
       \]
       où `deg_i^{+1} = deg_i + 1` correspond au degré dans `A + I`.

   - Stockez les couples `(i, j)` et les valeurs correspondantes dans des listes `indices` et `values`.

   - Construisez un tenseur clairsemé `A_hat` avec TensorFlow via `tf.sparse.SparseTensor(indices, values, (n_nodes, n_nodes))`, puis appliquez `tf.sparse.reorder`.

- **Question** : Expliquez en une phrase pourquoi cette normalisation symétrique `\tilde{D}^{-1/2}\tilde{A}\tilde{D}^{-1/2}` est préférable à une simple normalisation par le degré sortant.

---

## **3. Implémentation d’un GCN à deux couches**

On considère un GCN de la forme :

\[
H^{(1)} = \tanh(\hat{A} X W^{(0)}), \quad
H^{(2)} = \tanh(\hat{A} H^{(1)} W^{(1)}), \quad
\hat{Y} = \text{softmax}(H^{(2)} O),
\]

où :

- `X` est la matrice de caractéristiques `(n_nodes, n_features)`,
- `W^{(0)}` est de taille `(n_features, latent_dim)`,
- `W^{(1)}` est de taille `(latent_dim, latent_dim)`,
- `O` est de taille `(latent_dim, n_labels)`.

1. **Initialisation**

   - Définissez :
     - `latent_dim = 10` (par exemple).
     - `X = tf.constant(features, dtype=tf.float32)`.
     - `W`, `W2`, `O` comme des `tf.Variable` initialisés aléatoirement de tailles adaptées.
     - `labels_one_hot = tf.one_hot(labels, depth=n_labels)`.

2. **Pré-calcul de `A_hat X` (optionnel mais conseillé)**

   - Calculez une fois pour toutes `AX = tf.sparse.sparse_dense_matmul(A_hat, X)`.

3. **Forward pass**

   - Implémentez les étapes suivantes :
     - `layer_1 = tf.nn.tanh(tf.matmul(AX, W))`
     - `agg_2 = tf.sparse.sparse_dense_matmul(A_hat, layer_1)`
     - `layer_2 = tf.nn.tanh(tf.matmul(agg_2, W2))`
     - `out = tf.nn.softmax(tf.matmul(layer_2, O), axis=1)`

- **Question** : Donnez la dimension de chaque tenseur (`AX`, `layer_1`, `layer_2`, `out`).

---

## **4. Entraînement semi-supervisé**

1. **Split apprentissage / validation**

   - Choisissez un sous-ensemble de nœuds d’apprentissage (`index_train`) de taille 50% des nœuds (tirage aléatoire).
   - Créez un masque booléen `train_mask` de taille `(n_nodes,)` qui vaut `True` sur les indices d’apprentissage et `False` ailleurs.
   - De même, construisez éventuellement un `val_mask` pour les nœuds de validation.

2. **Boucle d’entraînement**

   - Utilisez un optimiseur simple (par exemple gradient descent avec un `learning_rate` donné).
   - À chaque époque :
     - Calculez la prédiction `out`.
     - Calculez la perte de classification croisée **uniquement** sur les nœuds d’apprentissage, par exemple :
       \[
       \mathcal{L} = \text{crossentropy}\big(labels\_one\_hot[train\_mask], \; out[train\_mask]\big).
       \]
     - Mettez à jour les paramètres `W`, `W2`, `O` via `tf.GradientTape`.

   - Affichez périodiquement la perte moyenne.

3. **Évaluation**

   - Calculez la précision de classification sur :
     - l’ensemble d’apprentissage (`train_mask`),
     - l’ensemble de validation (`val_mask`),
     - l’ensemble complet des nœuds.

- **Question** : Obtenez-vous une meilleure précision que celle d’un simple MLP appliqué directement sur les features sans graphe ? Pourquoi ?

---

## **5. Analyse et extensions**

- **Analyse de la profondeur** :
  - Modifiez l’architecture pour n’avoir qu’**une seule** couche cachée (une seule application de `A_hat`) et comparez les performances.
  - **Question** : Qu’observez-vous lorsque vous augmentez le nombre de couches de propagation (effet de sur-lissage) ?

- **Analyse des hyperparamètres** :
  - Testez différentes valeurs de `latent_dim` (par exemple 8, 16, 32).
  - Variez le nombre d’époques d’entraînement.

- **Question ouverte** : Proposez une amélioration possible de ce GCN (par exemple régularisation L2, dropout, normalisation des features, ajout d’une non-linéarité différente, etc.), et discutez de son impact empirique.