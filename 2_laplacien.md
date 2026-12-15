# **Exercice 2 : Matrice laplacienne, clustering spectral et débruitage**

**Contexte** : On manipule la matrice laplacienne d'un graphe sous ses trois usages vus en cours : couper un graphe en deux (vecteur de Fiedler), regrouper des points (clustering spectral) et lisser un signal bruité (algorithme de Taubin).

```
pip install networkx numpy matplotlib scikit-learn
```

---

## **1. Couper le Karate Club en deux**

### **1.1. Construction du Laplacien**

* Chargez le Karate Club (`nx.karate_club_graph`) et construisez sa matrice d'adjacence `A` avec `nx.to_numpy_array(G, weight=None)`.
* Construisez la matrice des degrés `D` et le Laplacien `L = D - A`.
* Tirez un vecteur `x` aléatoire et vérifiez numériquement que `xᵀLx` est égal à la somme des `(x_i - x_j)²` sur toutes les arêtes `(i, j)`.

### **1.2. Spectre**

* Calculez les valeurs propres et vecteurs propres de `L` avec `np.linalg.eigh`.
* **Question** : Que vaut la plus petite valeur propre ? Quel est le vecteur propre associé ?
* Supprimez quelques arêtes de façon à déconnecter le graphe en 2 puis 3 composants. Que devient la multiplicité de la valeur propre 0 ?

### **1.3. Vecteur de Fiedler**

* Extrayez le vecteur propre `x2` associé à la deuxième plus petite valeur propre, et séparez les nœuds selon le signe de `x2`.
* Visualisez le graphe en colorant les nœuds selon ce signe.
* Chaque nœud possède un attribut `club` (`G.nodes[i]["club"]`), qui indique le camp réellement choisi par chaque membre après la scission du club.
* **Question** : Combien de membres le vecteur de Fiedler classe-t-il correctement ? Où se situent les erreurs dans le graphe ?

### **1.4. Layout spectral**

* Dessinez le graphe en utilisant `(x2, x3)` comme coordonnées des nœuds.
* Faites de même pour un graphe cycle (`nx.cycle_graph(30)`) et une grille (`nx.grid_2d_graph(8, 8)`).

---

## **2. Clustering spectral**

* Générez un nuage de points avec `sklearn.datasets.make_moons(400, noise=0.06)`.
* Appliquez `KMeans` (2 clusters) directement sur les points et visualisez le résultat.
* Implémentez le clustering spectral :
  * construisez la matrice de similarité `S_ij = exp(-α ||x_i - x_j||²)` (diagonale nulle), avec `α = 30` ;
  * interprétez `S` comme la matrice d'adjacence d'un graphe pondéré et construisez son Laplacien ;
  * calculez le vecteur de Fiedler et séparez les points selon son signe.
* **Question** : Pourquoi le clustering spectral réussit-il là où k-means échoue ?
* Faites varier `α` (par exemple 1, 10, 30, 100). **Question** : Quel est le rôle de ce paramètre ?

---

## **3. Débruiter un signal sur le métro parisien**

On imagine un capteur de température dans chaque station du métro (`metro/subway.gexf`).

### **3.1. Signal et bruit**

* Chargez le graphe et fixez un ordre des nœuds (`nodes = list(G)`).
* Construisez le signal « réel » `s` : pour chaque station, `s = 25 - d`, où `d` est la distance (en nombre de stations) à `Châtelet`.
* Construisez le signal mesuré `x = s + ε`, où `ε` est un bruit gaussien d'écart-type 2.
* Calculez `sᵀLs` et `xᵀLx`. **Question** : Qu'observez-vous ? Pourquoi ?

### **3.2. Lissage laplacien simple**

* Construisez le Laplacien normalisé par marche aléatoire : `L_rw = I - D⁻¹A`.
* Appliquez la procédure itérative `x ← x - α L_rw x` avec `α = 0.5`.
* Tracez l'erreur quadratique moyenne (RMSE) entre le signal lissé et `s` en fonction du nombre d'itérations (jusqu'à 300).
* **Question** : Pourquoi l'erreur finit-elle par remonter ? Vers quoi converge le signal ?

### **3.3. Algorithme de Taubin**

* Implémentez l'algorithme de Taubin en alternant `x ← x - α L_rw x` et `x ← x + β L_rw x`, avec `α = 0.5` et `β = 0.53`.
* Superposez sa courbe d'erreur à celle du lissage simple.
* **Question** : Quel est l'avantage de Taubin ? Quel est son inconvénient ?
* Recommencez avec le Laplacien non normalisé `L = D - A` et les mêmes paramètres. **Question** : Que se passe-t-il ? Reliez ce comportement à la plus grande valeur propre de `L`, et comparez-la à celle de `L_rw`.

---

## **4. Pour aller plus loin : diffusion de la chaleur**

* Construisez un graphe « barbell » avec `nx.barbell_graph(10, 10)` (deux cliques reliées par une chaîne) et son Laplacien `L`.
* À partir de la diagonalisation `L = U Λ Uᵀ`, calculez le noyau de la chaleur `H_t = U exp(-tΛ) Uᵀ` pour `t = 1`.
* La colonne `i` de `H_t` donne la répartition de la chaleur à l'instant `t` lorsqu'on chauffe initialement le nœud `i`. Vérifiez que la quantité totale de chaleur est conservée.
* Visualisez le graphe en colorant les nœuds selon la chaleur reçue, en chauffant d'abord un nœud d'une clique, puis le nœud au milieu de la chaîne.
* Faites varier `t` (0.1, 1, 10, 100). **Question** : Vers quoi tend la répartition de la chaleur quand `t` devient grand ? Reliez ce résultat au spectre de `L`.
* Comparez les valeurs **triées** de la colonne d'un nœud de la clique de gauche et de celle d'un nœud de la clique de droite. **Question** : Qu'observez-vous ? Qu'est-ce que cela dit de ces deux nœuds ?
