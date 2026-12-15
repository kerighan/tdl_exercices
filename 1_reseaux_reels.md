# **Exercice 1 : Propriétés des réseaux réels et modèles aléatoires**

**Contexte** : On mesure sur trois réseaux réels les propriétés vues en cours (degré moyen, distribution des degrés, coefficient de clustering, longueur moyenne des plus courts chemins, composant géant), puis on les compare à ce que prédit le modèle d'Erdös-Rényi.

```
pip install networkx numpy matplotlib
```

Documentation : https://networkx.org/documentation/stable/index.html

---

## **1. Échauffement : le Karate Club**

* Chargez le graphe du Zachary Karate Club (`nx.karate_club_graph`).
* Affichez le nombre de nœuds `n`, le nombre d'arêtes `m`, le degré moyen `<k>` et le degré maximal.
* Visualisez le graphe avec `nx.draw_networkx`.
* Implémentez une fonction `get_clustering_coefficient(G, node)` qui calcule le coefficient de clustering local d'un nœud **sans** utiliser la fonction native : aidez-vous de `G.neighbors` et `nx.subgraph`.
* Déduisez-en une fonction calculant le coefficient de clustering moyen du graphe, et vérifiez vos résultats avec `nx.clustering` et `nx.average_clustering`.

---

## **2. Un réseau de citations : Cora**

### **2.1. Mesures**

* Chargez le graphe `G` depuis `cora/G.gexf` (avec `nx.read_gexf`).
* Calculez `n`, `m`, `<k>` et le degré maximal.
* Combien y a-t-il de composants connexes ? Quelle proportion des nœuds appartient au composant géant ?
* Tracez la distribution des degrés, en échelle linéaire puis en échelle log-log.
* Calculez le coefficient de clustering moyen `C`.

### **2.2. Longueur moyenne des plus courts chemins**

Le calcul exact de `<L>` sur le composant géant prend plusieurs dizaines de secondes.

* Implémentez une fonction `approx_average_path_length(G, n_pairs=500)` qui tire au hasard des paires de nœuds distincts du composant géant et renvoie la moyenne de `nx.shortest_path_length` sur ces paires.
* **Question** : Votre estimation est-elle stable d'une exécution à l'autre ? Comment évolue-t-elle avec `n_pairs` ?

### **2.3. Comparaison avec un graphe aléatoire**

* Générez un graphe aléatoire de même taille avec `nx.gnm_random_graph(n, m)`.
* Calculez pour ce graphe les mêmes quantités, et remplissez le tableau :

| | Cora | G(n, m) | Formule Erdös-Rényi |
|---|---|---|---|
| Degré maximal | | | |
| Proportion du composant géant | | | |
| Coefficient de clustering `C` | | | `<k> / n` |
| Longueur moyenne `<L>` | | | `ln(n) / ln(<k>)` |

* Superposez les deux distributions des degrés sur un même graphique log-log.
* **Question** : Quelles propriétés de Cora le modèle aléatoire reproduit-il correctement ? Lesquelles ne reproduit-il pas du tout ?

---

## **3. Transition de phase dans G(n, p)**

* Fixez `n = 2000`. Pour un degré moyen `<k>` variant de 0 à 4 par pas de 0.1, générez un graphe `nx.gnp_random_graph(n, p)` avec `p = <k> / (n - 1)`.
* Pour chaque valeur, calculez `s`, la proportion des nœuds appartenant au plus grand composant connexe (moyennez sur quelques tirages).
* Tracez `s` en fonction de `<k>`.
* **Question** : À partir de quelle valeur de `<k>` le composant géant apparaît-il ? Est-ce conforme au cours ?
* **Bonus** : Le cours donne l'équation `s = 1 - exp(-<k> s)`. Résolvez-la numériquement (itération de point fixe) pour chaque `<k>` et superposez la courbe théorique à vos mesures.

---

## **4. Un réseau spatial : le métro parisien**

### **4.1. Le métro est-il un small-world ?**

* Chargez le graphe situé ici : `metro/subway.gexf`.
* Calculez `n`, `m`, `<k>`, `C`, `<L>` et le diamètre (le graphe est petit : le calcul exact est possible).
* Identifiez les deux stations les plus éloignées l'une de l'autre.
* Comparez `C` et `<L>` à ceux d'un graphe `G(n, m)` de même taille (attention : ce dernier n'est pas forcément connexe, restreignez-vous à son composant géant).
* **Question** : Le métro parisien est-il un réseau small-world ? Pourquoi, d'après vous ?

### **4.2. Ajouter des raccourcis**

* Ajoutez `r` arêtes aléatoires au graphe du métro, pour `r = 5, 10, 20, 40`, et mesurez `<L>` à chaque fois (moyennez sur une vingtaine de tirages).
* Tracez `<L>` en fonction de `r`.
* **Question** : Quel modèle vu en cours ce résultat illustre-t-il ?
* Tirez 300 paires de stations non reliées. Laquelle de ces 300 nouvelles liaisons raccourcirait le plus `<L>` ?

### **4.3. Bonus : robustesse**

* En simulant la fermeture de chaque station (suppression du nœud), identifiez les 5 stations dont la fermeture rallongerait le plus `<L>`. Si la suppression déconnecte le graphe, calculez `<L>` sur le plus grand composant et notez le nombre de stations isolées.

---

## **5. Pour aller plus loin**

* À l'aide de `nx.watts_strogatz_graph(n, k, p)` avec `n = 1000` et `k = 10`, tracez `C(p) / C(0)` et `L(p) / L(0)` pour `p` variant de `1e-4` à `1` (échelle logarithmique en abscisse).
* **Question** : Dans quelle plage de `p` le graphe est-il à la fois fortement clusterisé et de faible diamètre ?
