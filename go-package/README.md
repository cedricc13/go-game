# GoMaster AI - Joueur de Go pour le Tournoi Enseirb-Matmeca

## Description
GoMaster AI est un joueur de Go implémentant l'algorithme Monte Carlo Tree Search (MCTS) avec des heuristiques sophistiquées pour le jeu de Go sur un plateau 8x8.

## Techniques Utilisées

### 1. Monte Carlo Tree Search (MCTS)
- Implémentation de l'algorithme MCTS avec les quatre phases classiques :
  - Selection : Utilisation de la formule UCT (Upper Confidence Bound for Trees)
  - Expansion : Création de nouveaux nœuds pour explorer l'arbre de jeu
  - Simulation : Jeux aléatoires pour évaluer les positions
  - Backpropagation : Mise à jour des statistiques des nœuds

### 2. Heuristiques
- Évaluation de position basée sur plusieurs facteurs :
  - Contrôle du territoire
  - Nombre de libertés des pierres
  - Pierres capturées
  - Contrôle du centre
  - Patterns d'ouverture prédéfinis

### 3. Gestion du Temps
- Allocation intelligente du temps de réflexion (30 minutes par partie)
- Utilisation de 1% du temps total par coup
- Stratégie d'ouverture rapide pour les premiers coups

### 4. Structures de Données
- Utilisation efficace des structures de données de Goban.py
- Implémentation d'un arbre MCTS optimisé
- Gestion efficace de la mémoire pour les simulations

## Points Forts
1. **Stratégie d'Ouverture** : Utilisation de coups d'ouverture prédéfinis pour un début de partie solide
2. **Évaluation Sophistiquée** : Heuristique complexe prenant en compte multiple facteurs
3. **Gestion du Temps** : Allocation intelligente du temps de réflexion
4. **Exploration-Exploitation** : Équilibre entre exploration de nouvelles stratégies et exploitation des coups prometteurs

## Comment Utiliser
1. Le joueur est prêt à être utilisé dans le tournoi
2. Aucun paramètre supplémentaire n'est nécessaire
3. Le joueur respecte l'interface PlayerInterface

## Auteurs
Derache Cédric - Larragueta César