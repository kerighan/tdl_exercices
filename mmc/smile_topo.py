from rdkit import Chem
import toponetx as tnx
import networkx as nx
import matplotlib.pyplot as plt


def get_standard_functional_groups():
    return {
        "Methyl": "[CH3]",
        "Amide": "[NX3][CX3](=[OX1])",
        "Amine_Tertiary": "[NX3H0;!$([NX3][CX3](=[OX1]))]",
        "Imine": "[CX3]=[NX2]",
        "Alkene": "[CX3]=[CX3]",
        "Ketone": "[#6][CX3](=[OX1])[#6]",
    }


def smiles_to_topology(smiles, add_rings_as_cells=True, functional_groups=None):
    mol = Chem.MolFromSmiles(smiles)
    if mol is None:
        return None

    # --- ÉTAPE CLÉ : KEKULIZATION ---
    # On force RDKit à dessiner des liaisons simples et doubles explicites
    # au lieu de "cercles aromatiques". Cela révèle les alcènes et imines.
    Chem.Kekulize(mol, clearAromaticFlags=True)

    cc = tnx.CellComplex()

    # Construction du Cell Complex (Géométrie)
    for atom in mol.GetAtoms():
        cc.add_node(
            atom.GetIdx(), atomic_num=atom.GetAtomicNum(), symbol=atom.GetSymbol()
        )

    for bond in mol.GetBonds():
        u, v = bond.GetBeginAtomIdx(), bond.GetEndAtomIdx()
        cc.add_edge(u, v, bond_type=str(bond.GetBondType()))

    if add_rings_as_cells:
        # Note: Sur une molécule Kékulisée, la détection de cycle fonctionne toujours
        ssr = Chem.GetSymmSSSR(mol)
        for ring in ssr:
            cc.add_cell(list(ring), rank=2)

    # Construction de l'Hypergraphe (Sémantique)
    hg = tnx.ColoredHyperGraph()
    for atom in mol.GetAtoms():
        hg.add_node(atom.GetIdx())

    # Ajout des liaisons
    for bond in mol.GetBonds():
        hg.add_cell([bond.GetBeginAtomIdx(), bond.GetEndAtomIdx()], type="bond")

    # Détection des Groupes Fonctionnels
    if functional_groups:
        for name, smarts in functional_groups.items():
            pattern = Chem.MolFromSmarts(smarts)
            # Important : Comme on a modifié mol, on s'assure que le pattern match la forme Kékuisée
            matches = mol.GetSubstructMatches(pattern)
            for match in matches:
                # On trie le tuple pour éviter les doublons d'ordre (0,1) vs (1,0)
                match_sorted = tuple(sorted(match))
                print(f"Match trouvé : {match_sorted} -> {name}")
                hg.add_cell(list(match), type="functional_group", name=name)

    return cc, hg


if __name__ == "__main__":
    # --- Exemple d'utilisation ---
    caffeine_smiles = "CN1C=NC2=C1C(=O)N(C(=O)N2C)C"
    fg_patterns = get_standard_functional_groups()

    # Execution
    cell_complex, hypergraph = smiles_to_topology(
        caffeine_smiles, functional_groups=fg_patterns
    )

    # --- Affichage des statistiques ---
    print(f"Molécule : Caféine")
    print("-" * 30)
    print("CELL COMPLEX (Géométrie) :")
    print(f"Nodes : {len(cell_complex.nodes)}")
    print(f"Edges : {len(cell_complex.edges)}")
    print(f"2-Cells (Cycles) : {len(cell_complex.cells)} (Attendu : 2)")
    print("-" * 30)
    print("HYPERGRAPH (Sémantique) :")
    # Note : len(hypergraph.cells) compte toutes les hyper-arêtes (liaisons + groupes)
    print(f"Hyperedges Totaux : {len(hypergraph.cells)}")

    # Affichage de la matrice d'adjacence pour vérifier la structure de l'hypergraphe
    adj_matrix = hypergraph.adjacency_matrix(rank=0, via_rank=1)
    print("\nMatrice d'adjacence de l'hypergraphe (rank=0, via_rank=1) :")
    print(adj_matrix.toarray())

    # Visualisation de la matrice d'adjacence
    plt.figure(figsize=(8, 6))
    plt.spy(adj_matrix, precision=0, markersize=5)
    plt.title("Matrice d'adjacence de l'hypergraphe")
    plt.xlabel("Noeuds")
    plt.ylabel("Noeuds")
    plt.show()

    # Visualisation du Cell Complex
    nx_graph = nx.Graph(cell_complex.skeleton(rank=1))
    pos = nx.spring_layout(nx_graph)
    # dictionnaire: id_noeud -> symbole d'atome ("C", "N", "O", "H", ...)
    labels = {n: cell_complex.nodes[n]["symbol"] for n in nx_graph.nodes()}
    plt.figure(figsize=(8, 6))
    nx.draw(
        nx_graph,
        pos,
        labels=labels,
        with_labels=True,
        node_color="lightblue",
        node_size=500,
        font_size=10,
    )
    plt.title("Cell Complex (Squelette)")
    plt.show()

    # Filtrage pour vérifier les groupes fonctionnels
    # Note : L'accès aux attributs peut varier selon la version, on itère simplement
    fg_count = 0
    for cell in hypergraph.cells:
        # Dans TopoNetX, accéder aux attributs d'une cell peut nécessiter get_cell_attributes ou similaire
        # Ici, on suppose que l'objet cell stocke les métadonnées ou on regarde la structure
        pass

    # Pour compter les groupes fonctionnels spécifiquement, on peut regarder la taille des cellules > 2
    # ou vérifier les attributs si stockés (dépend de la version de TopoNetX utilisée)
    large_cells = [c for c in hypergraph.cells if len(c) > 2]
    print(f"Hyperedges complexes (taille > 2, ex: Amides/Cycles) : {len(large_cells)}")
