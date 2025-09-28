import time
import Goban 
import random
import torch
from playerInterface import *
from TPGO_utils import GoEval, situation_to_tensor, get_stone_positions

class myPlayer(PlayerInterface):
    def __init__(self):
        self._board = Goban.Board()
        self._mycolor = None
        self._time_limit = 30 * 60  # 30 minutes en secondes
        print(f"[TIME] Initial time limit set to: {self._time_limit} seconds")
        self._start_time = None
        self._time_for_this_move = None
        self._total_time_used = 0  # Pour suivre le temps total utilisé
        
        # Pour l'adaptation dynamique du temps
        self._moves_played = 0
        self._avg_moves_per_game = 85  # Estimation initiale
        self._time_budget_factor = 1.0  # Facteur d'ajustement du budget temps

        self._opening_moves = [
            "C3", "F3", "C6", "F6",
            "D3", "E3", "D6", "E6",
            "B4", "G4", "B5", "G5",
            "D4", "E4", "D5", "E5",
            "C4", "F4", "C5", "F5"
        ]
        self._move_count = 0

        # Cache pour éviter de recalculer les positions déjà évaluées
        self._position_cache = {}

        # Initialisation du CNN
        self._device = torch.device("mps" if torch.backends.mps.is_available() else "cpu")
        print(f"[INFO] Using device: {self._device}")
        self._model = GoEval()
        self._model.load_state_dict(torch.load("GoGoDancer.pth", map_location=self._device))
        self._model.to(self._device)
        self._model.eval()

    def getPlayerName(self):
        return "Recursive-CNN-Max"

    def getPlayerMove(self):
        # Calcul dynamique du temps pour ce coup
        self._calculate_time_budget()
        
        self._start_time = time.perf_counter()
        print(f"[DEBUG] Starting move search at time {self._start_time}")
        
        if self._move_count < 4:
            # Pour les coups d'ouverture, jouer immédiatement sans calcul
            print("[DEBUG] Opening phase, playing immediate move")
            move = self._get_opening_move()
            end_time = time.perf_counter()
            self._update_time_tracking(end_time - self._start_time)
            return move

        try:
            # Itérative deepening avec budget temps
            print(f"[DEBUG] Starting iterative deepening search, time budget: {self._time_for_this_move:.2f}s")
            search_start = time.perf_counter()
            
            best_move = self._iterative_deepening_search()
            search_time = time.perf_counter() - search_start
            print(f"[DEBUG] Search completed in {search_time:.2f}s")
            
            if best_move not in self._board.legal_moves():
                print("[WARNING] Illegal move suggested, fallback to random.")
                best_move = random.choice(self._board.legal_moves())
            
            move_name = Goban.Board.flat_to_name(best_move)
            self._board.push(best_move)
            self._move_count += 1
            self._moves_played += 1
            
            # Mise à jour du temps utilisé
            end_time = time.perf_counter()
            time_used = end_time - self._start_time
            self._update_time_tracking(time_used)
            
            print(f"[TIME] Move {self._move_count}: {time_used:.2f}s used, {self._time_limit - self._total_time_used:.2f}s remaining")
            return move_name
        except Exception as e:
            print(f"[ERROR] During move search: {e}")
            import traceback
            traceback.print_exc()
            
            legal_moves = self._board.legal_moves()
            if legal_moves:
                # Même en cas d'erreur, essayer de faire quelques calculs utiles
                print("[DEBUG] Doing random simulations due to error")
                most_wins = 0
                best_move = random.choice(legal_moves)
                
                # Faire des simulations rapides pour chaque coup légal
                for move in legal_moves:
                    wins = 0
                    for _ in range(20):  # 20 simulations par coup
                        board_copy = Goban.Board(self._board)
                        board_copy.push(move)
                        
                        # Jouer une partie aléatoire
                        while not board_copy.is_game_over() and board_copy.legal_moves():
                            board_copy.push(random.choice(board_copy.legal_moves()))
                            
                        # Vérifier qui a gagné
                        if board_copy.result() == "0-1" and self._mycolor == Goban.Board._BLACK:
                            wins += 1
                        elif board_copy.result() == "1-0" and self._mycolor == Goban.Board._WHITE:
                            wins += 1
                            
                    if wins > most_wins:
                        most_wins = wins
                        best_move = move
                
                self._board.push(best_move)
                self._move_count += 1
                self._moves_played += 1
                
                # Mise à jour du temps en cas d'erreur
                end_time = time.perf_counter()
                self._update_time_tracking(end_time - self._start_time)
                
                return Goban.Board.flat_to_name(best_move)
            else:
                return "PASS"

    def _update_time_tracking(self, time_used):
        """Met à jour le suivi du temps."""
        self._total_time_used += time_used
        # Ajuster le facteur de budget temps si on utilise trop/pas assez
        remaining_ratio = (self._time_limit - self._total_time_used) / self._time_limit
        expected_moves_remaining = self._avg_moves_per_game - self._moves_played
        if expected_moves_remaining > 0:
            expected_remaining_ratio = expected_moves_remaining / self._avg_moves_per_game
            # Ajuster le facteur en fonction de l'écart
            if remaining_ratio < expected_remaining_ratio * 0.8:
                # On utilise trop de temps, réduire le budget
                self._time_budget_factor *= 0.9
                print(f"[TIME] Reducing time budget factor to {self._time_budget_factor:.2f}")
            elif remaining_ratio > expected_remaining_ratio * 1.2:
                # On a beaucoup de temps restant, augmenter le budget
                self._time_budget_factor *= 1.1
                print(f"[TIME] Increasing time budget factor to {self._time_budget_factor:.2f}")

    def _calculate_time_budget(self):
        """Calcul adaptatif du budget temps pour ce coup."""
        remaining_time = self._time_limit - self._total_time_used
        expected_moves_remaining = max(self._avg_moves_per_game - self._moves_played, 5)  # Au moins 5 coups restants
        
        # Budget de base = temps restant divisé par coups restants
        base_budget = remaining_time / expected_moves_remaining
        
        # Ajustement selon la phase de jeu
        phase_factor = 1.0
        if self._move_count < 20:  # Début de partie
            phase_factor = 0.8
        elif self._move_count > 60:  # Fin de partie
            phase_factor = 1.2
        
        # Budget final avec facteurs d'ajustement
        self._time_for_this_move = base_budget * phase_factor * self._time_budget_factor
        
        # Limites de sécurité
        self._time_for_this_move = min(self._time_for_this_move, remaining_time * 0.5)  # Max 50% du temps restant
        self._time_for_this_move = max(self._time_for_this_move, 1.0)  # Au moins 1 seconde
        
        print(f"[TIME] Budget for move {self._move_count+1}: {self._time_for_this_move:.2f}s")

    def _get_opening_move(self):
        """Sélectionne rapidement un coup d'ouverture prédéfini."""
        legal_moves = self._board.legal_moves()
        
        # Parcourir les coups d'ouverture prédéfinis et jouer le premier légal
        for move in self._opening_moves:
            flat_move = Goban.Board.name_to_flat(move)
            if flat_move in legal_moves:
                print(f"[OPENING] Playing predefined move {move}")
                self._board.push(flat_move)
                self._move_count += 1
                self._moves_played += 1
                return move
                
        # Si aucun coup d'ouverture n'est légal, prendre un coup aléatoire
        print("[OPENING] No predefined opening move is legal, selecting random move")
        best_move = random.choice(legal_moves)
        self._board.push(best_move)
        self._move_count += 1
        self._moves_played += 1
        return Goban.Board.flat_to_name(best_move)

    def _iterative_deepening_search(self):
        """Recherche avec approfondissement itératif pour utiliser tout le temps disponible."""
        start_time = time.perf_counter()
        best_move = None
        best_score = -float("inf")
        nodes_evaluated = 0
        
        # Au lieu d'un temps minimum, on va forcer un nombre minimal de calculs
        min_search_iterations = 2  # Forcer au moins 2 itérations complètes
        max_search_time = min(self._time_for_this_move * 0.95, 15)  # Maximum 95% du temps alloué ou 15 secondes
        max_depth = 5  # Limiter la profondeur maximale pour éviter les erreurs
        
        print(f"[DEBUG] _iterative_deepening_search started at {start_time:.2f}, will do at least {min_search_iterations} iterations")
        
        # Commencer par une évaluation rapide de tous les coups légaux
        legal_moves = self._board.legal_moves()
        if not legal_moves:
            print("[DEBUG] No legal moves found, returning None")
            return None  # Pas de coup légal
            
        # Première passe pour trouver un coup de base
        move_scores = []
        for move in legal_moves:
            try:
                temp_board = Goban.Board(self._board)
                temp_board.push(move)
                score = self._evaluate_position(temp_board)
                move_scores.append((move, score))
                nodes_evaluated += 1
                
                if score > best_score:
                    best_score = score
                    best_move = move
            except Exception as e:
                print(f"[ERROR] During initial evaluation of move {Goban.Board.flat_to_name(move)}: {e}")
                continue
                
        # Forcer l'exploration plus longue
        eval_time = time.perf_counter() - start_time
        print(f"[TIME] Initial evaluation completed in {eval_time:.2f}s")
        print(f"[DEBUG] Best move after initial evaluation: {Goban.Board.flat_to_name(best_move) if best_move else 'None'}, score: {best_score:.4f}")
        
        # Si aucun coup n'a pu être évalué, choisir un coup aléatoire
        if not move_scores:
            print("[ERROR] No moves could be evaluated, selecting random move")
            if legal_moves:
                best_move = random.choice(legal_moves)
            return best_move
        
        # Variables pour s'assurer que nous explorons suffisamment
        depth = 1
        total_iterations = 0
        
        # Statistiques pour chaque coup
        move_stats = {move: {'wins': 0, 'visits': 0} for move, _ in move_scores}
        
        # Continuer la recherche jusqu'à avoir fait au moins min_search_iterations
        # ou jusqu'à avoir presque épuisé le temps
        while total_iterations < min_search_iterations or (time.perf_counter() - start_time < max_search_time and depth <= max_depth):
            iteration_start = time.perf_counter()
            current_time = time.perf_counter() - start_time
            print(f"[DEBUG] Starting iteration {total_iterations+1} at depth {depth} ({current_time:.2f}s elapsed)")
            
            depth_start_time = time.perf_counter()
            
            # Trions les coups pour explorer d'abord les plus prometteurs
            sorted_moves = sorted(move_scores, key=lambda x: x[1], reverse=True)
            
            # Stratégie adaptative: limiter le nombre de coups explorés pour éviter les erreurs
            exploration_width = min(len(sorted_moves), 3 + total_iterations, 5)  # Maximum 5 coups
            moves_to_explore = sorted_moves[:exploration_width]
            print(f"[SEARCH] Exploring {len(moves_to_explore)} moves at depth {depth}")
            
            # Explorer la profondeur actuelle
            depth_nodes = 0
            improved = False
            
            for i, (move, _) in enumerate(moves_to_explore):
                # Vérifier si on a encore du temps
                current_time = time.perf_counter() - start_time
                if current_time >= max_search_time and total_iterations >= min_search_iterations:
                    print(f"[TIME] Time limit reached during depth {depth}, move {i+1}/{len(moves_to_explore)}")
                    break
                    
                try:
                    temp_board = Goban.Board(self._board)
                    temp_board.push(move)
                    
                    # Recherche à cette profondeur avec gestion d'erreur
                    score, nodes = self._depth_limited_search(temp_board, depth, -float("inf"), float("inf"), False)
                    depth_nodes += nodes
                    
                    # Mettre à jour les statistiques pour ce coup
                    move_stats[move]['visits'] += 1
                    if score > 0.5:  # Considéré comme une "victoire"
                        move_stats[move]['wins'] += 1
                    
                    # Mettre à jour le meilleur coup si nécessaire
                    if score > best_score:
                        best_score = score
                        best_move = move
                        improved = True
                        print(f"[DEBUG] New best move: {Goban.Board.flat_to_name(move)}, score: {score:.4f}")
                    
                    # Mettre à jour les scores pour le prochain niveau
                    for j, (m, _) in enumerate(move_scores):
                        if m == move:
                            move_scores[j] = (move, score)
                            break
                except Exception as e:
                    print(f"[ERROR] Exception during search for move {Goban.Board.flat_to_name(move)}: {e}")
            
            # Statistiques pour cette profondeur
            depth_time = time.perf_counter() - depth_start_time
            nodes_evaluated += depth_nodes
            print(f"[SEARCH] Depth {depth}: {depth_nodes} nodes, {depth_time:.2f}s, improved: {improved}")
            
            total_iterations += 1
            iteration_time = time.perf_counter() - iteration_start
            print(f"[DEBUG] Iteration {total_iterations} took {iteration_time:.2f}s")
            
            # Si nous avons fait au moins le minimum d'itérations et que la dernière a été très longue
            # ou génère des erreurs, arrêter
            if total_iterations >= min_search_iterations and (iteration_time > 15 or depth_nodes == 0):
                print(f"[DEBUG] Stopping search after iteration {total_iterations} due to long iteration or errors")
                break
            
            # Après quelques itérations, essayer des simulations Monte Carlo
            if total_iterations % 2 == 0 and total_iterations >= min_search_iterations:
                print(f"[SEARCH] Doing Monte Carlo simulations after iteration {total_iterations}")
                try:
                    mc_improved = self._do_monte_carlo_simulations(legal_moves, best_score, 100)
                    if mc_improved[0]:
                        best_score = mc_improved[1]
                        best_move = mc_improved[2]
                        print(f"[DEBUG] Monte Carlo found better move: {Goban.Board.flat_to_name(best_move)}, score: {best_score:.4f}")
                except Exception as e:
                    print(f"[ERROR] Exception during Monte Carlo simulations: {e}")
            
            # N'augmenter la profondeur que si l'itération actuelle s'est bien passée
            if depth_nodes > 0:
                depth += 1
            else:
                print(f"[WARNING] No nodes evaluated at depth {depth}, not increasing depth")
        
        # Vérification finale du temps utilisé
        total_time = time.perf_counter() - start_time
        print(f"[DEBUG] Search completed after {total_time:.2f}s with {total_iterations} iterations")
        
        # Statistiques des coups explorés
        print("[STATS] Move statistics:")
        for move, stats in move_stats.items():
            if stats['visits'] > 0:
                win_rate = stats['wins'] / stats['visits']
                print(f"  {Goban.Board.flat_to_name(move)}: {win_rate:.2f} win rate ({stats['wins']}/{stats['visits']})")
        
        # Afficher les statistiques finales
        print(f"[SEARCH] Complete: best move {Goban.Board.flat_to_name(best_move) if best_move else 'None'}, "
              f"score: {best_score:.4f}, nodes: {nodes_evaluated}, time: {total_time:.2f}s")
              
        # En cas d'échec complet, on prend un coup aléatoire
        if best_move is None and legal_moves:
            best_move = random.choice(legal_moves)
            print(f"[DEBUG] No best move found, selecting random move: {Goban.Board.flat_to_name(best_move)}")
            
        return best_move

    def _do_monte_carlo_simulations(self, legal_moves, current_best_score, num_simulations):
        """Effectue des simulations Monte Carlo pour explorer l'espace de recherche plus largement."""
        print(f"[MONTE CARLO] Starting {num_simulations} simulations")
        start_time = time.perf_counter()
        improved = False
        best_score = current_best_score
        best_move = None
        
        # Statistiques pour chaque coup
        move_stats = {move: {'wins': 0, 'visits': 0} for move in legal_moves}
        
        # Nombre de simulations par coup - répartir équitablement
        sims_per_move = max(5, num_simulations // len(legal_moves))
        
        # Pour chaque coup légal
        for move in legal_moves:
            # Combien de simulations pour ce coup
            local_sims = min(sims_per_move, num_simulations)
            num_simulations -= local_sims
            
            wins = 0
            # Faire les simulations pour ce coup
            for _ in range(local_sims):
                # Vérifier si on a encore du temps
                if time.perf_counter() - self._start_time >= self._time_for_this_move * 0.95:
                    print("[MONTE CARLO] Time limit reached, stopping simulations")
                    break
                    
                # Créer un nouveau plateau
                board_copy = Goban.Board(self._board)
                board_copy.push(move)
                
                # Faire un rollout (partie aléatoire jusqu'à la fin)
                while not board_copy.is_game_over() and board_copy.legal_moves():
                    board_copy.push(random.choice(board_copy.legal_moves()))
                
                # Évaluer la position finale
                result = board_copy.result()
                is_win = (result == "0-1" and self._mycolor == Goban.Board._BLACK) or \
                         (result == "1-0" and self._mycolor == Goban.Board._WHITE)
                
                # Mettre à jour les statistiques
                move_stats[move]['visits'] += 1
                if is_win:
                    move_stats[move]['wins'] += 1
                    wins += 1
            
            # Calculer le score pour ce coup
            if move_stats[move]['visits'] > 0:
                win_rate = move_stats[move]['wins'] / move_stats[move]['visits']
                score = win_rate
                
                # Mettre à jour le meilleur coup si nécessaire
                if score > best_score:
                    best_score = score
                    best_move = move
                    improved = True
            
            # Si on a épuisé le temps, sortir
            if time.perf_counter() - self._start_time >= self._time_for_this_move * 0.95:
                break
        
        # Statistiques des coups explorés
        print("[MONTE CARLO] Move statistics:")
        for move, stats in move_stats.items():
            if stats['visits'] > 0:
                win_rate = stats['wins'] / stats['visits']
                print(f"  {Goban.Board.flat_to_name(move)}: {win_rate:.2f} win rate ({stats['wins']}/{stats['visits']})")
        
        mc_time = time.perf_counter() - start_time
        print(f"[MONTE CARLO] Completed in {mc_time:.2f}s, improved: {improved}")
        return (improved, best_score, best_move)

    def _depth_limited_search(self, board, depth, alpha, beta, is_max):
        """Recherche alpha-beta avec limite de profondeur."""
        try:
            # Vérifier si on a épuisé notre temps
            if time.perf_counter() - self._start_time >= self._time_for_this_move * 0.95:
                return self._evaluate_position(board), 1
                
            # Position terminale ou profondeur max atteinte
            if depth == 0 or board.is_game_over() or not board.legal_moves():
                return self._evaluate_position(board), 1
                
            nodes_evaluated = 1
            
            # Position avec la perspective du joueur actif
            current_player = board._nextPlayer
            my_turn = (current_player == self._mycolor)
            
            # Si on maximise (notre tour) ou minimise (tour adversaire)
            if my_turn == is_max:
                max_score = -float("inf")
                legal_moves = board.legal_moves()
                
                # Protection contre les problèmes potentiels
                if not legal_moves:
                    return self._evaluate_position(board), nodes_evaluated
                
                # Evaluer rapidement les coups pour tri alpha-beta
                move_scores = []
                for move in legal_moves:
                    try:
                        temp_board = Goban.Board(board)
                        temp_board.push(move)
                        score = self._evaluate_position(temp_board)
                        move_scores.append((move, score))
                    except Exception as e:
                        print(f"[ERROR] During move evaluation: {e}")
                        continue  # Ignorer ce coup en cas d'erreur
                
                # Si aucun coup n'a pu être évalué
                if not move_scores:
                    return self._evaluate_position(board), nodes_evaluated
                
                # Explorer les coups dans l'ordre décroissant de score
                sorted_moves = sorted(move_scores, key=lambda x: x[1], reverse=True)
                
                for move, _ in sorted_moves:
                    try:
                        temp_board = Goban.Board(board)
                        temp_board.push(move)
                        
                        # Limiter la profondeur pour éviter les bugs potentiels
                        next_depth = min(depth - 1, 5)  # Ne jamais aller au-delà de 5 de profondeur
                        
                        score, nodes = self._depth_limited_search(temp_board, next_depth, alpha, beta, not is_max)
                        nodes_evaluated += nodes
                        
                        max_score = max(max_score, score)
                        alpha = max(alpha, score)
                        
                        if beta <= alpha:
                            break  # Coupure alpha
                    except Exception as e:
                        print(f"[ERROR] During max search: {e}")
                        continue  # Ignorer ce coup en cas d'erreur
                            
                return max_score, nodes_evaluated
            else:
                min_score = float("inf")
                legal_moves = board.legal_moves()
                
                # Protection contre les problèmes potentiels
                if not legal_moves:
                    return self._evaluate_position(board), nodes_evaluated
                
                # Evaluer rapidement les coups pour tri alpha-beta
                move_scores = []
                for move in legal_moves:
                    try:
                        temp_board = Goban.Board(board)
                        temp_board.push(move)
                        score = self._evaluate_position(temp_board)
                        move_scores.append((move, score))
                    except Exception as e:
                        print(f"[ERROR] During move evaluation: {e}")
                        continue  # Ignorer ce coup en cas d'erreur
                
                # Si aucun coup n'a pu être évalué
                if not move_scores:
                    return self._evaluate_position(board), nodes_evaluated
                
                # Explorer les coups dans l'ordre croissant de score
                sorted_moves = sorted(move_scores, key=lambda x: x[1])
                
                for move, _ in sorted_moves:
                    try:
                        temp_board = Goban.Board(board)
                        temp_board.push(move)
                        
                        # Limiter la profondeur pour éviter les bugs potentiels
                        next_depth = min(depth - 1, 5)  # Ne jamais aller au-delà de 5 de profondeur
                        
                        score, nodes = self._depth_limited_search(temp_board, next_depth, alpha, beta, not is_max)
                        nodes_evaluated += nodes
                        
                        min_score = min(min_score, score)
                        beta = min(beta, score)
                        
                        if beta <= alpha:
                            break  # Coupure beta
                    except Exception as e:
                        print(f"[ERROR] During min search: {e}")
                        continue  # Ignorer ce coup en cas d'erreur
                            
                return min_score, nodes_evaluated
        except Exception as e:
            # En cas d'erreur, retourner une évaluation de base
            print(f"[ERROR] Global exception in _depth_limited_search: {e}")
            try:
                return self._evaluate_position(board), 1
            except:
                # Si même l'évaluation échoue, retourner une valeur par défaut
                return 0.5, 1

    def _evaluate_position(self, board, debug=False):
        """Évalue une position en combinant CNN et heuristiques."""
        try:
            # Vérifier si cette position est dans le cache
            board_hash = str(board)
            if board_hash in self._position_cache:
                return self._position_cache[board_hash]
                
            # Extraction des pierres et conversion en tenseur
            black = get_stone_positions(board, Goban.Board._BLACK)
            white = get_stone_positions(board, Goban.Board._WHITE)
            tensor = situation_to_tensor(black, white).unsqueeze(0).to(self._device)
            
            # Évaluation par le CNN
            with torch.no_grad():
                winrate_black = self._model(tensor).item()
            
            cnn_score = winrate_black if self._mycolor == Goban.Board._BLACK else 1 - winrate_black
            
            # Calcul des heuristiques (avec gestion d'erreur)
            try:
                heur_score = self._heuristic_score(board)
            except Exception as e:
                print(f"[ERROR] During heuristic evaluation: {e}")
                heur_score = 0.5  # Valeur neutre en cas d'erreur
            
            # Score final combiné
            final_score = 0.7 * cnn_score + 0.3 * heur_score
            
            if debug:
                print(f"[DEBUG] CNN: {cnn_score:.3f}, Heur: {heur_score:.3f} => Final: {final_score:.3f}")
                
            # Stocker dans le cache
            self._position_cache[board_hash] = final_score
            
            return final_score
        except Exception as e:
            print(f"[ERROR] Global exception in _evaluate_position: {e}")
            return 0.5  # Valeur neutre en cas d'erreur

    def _heuristic_score(self, board):
        """Calcul heuristique du score de la position."""
        score = 0.0
        size = 8  # La taille du plateau Go est fixe à 8x8
        center_x, center_y = size // 2, size // 2
        
        # Comptage des pierres et différence
        my_stones = 0
        enemy_stones = 0
        
        # Boucle unique pour analyser le plateau
        for i in range(len(board)):
            stone = board[i]
            if stone == Goban.Board._EMPTY:
                continue
                
            # Coordonnées (x, y)
            x, y = divmod(i, size)
            
            if stone == self._mycolor:
                my_stones += 1
                
                # Libertés
                liberties = len([n for n in self._get_neighbors(board, i) if board[n] == Goban.Board._EMPTY])
                score += liberties * 0.05
                
                # Distance au centre
                dist = ((x - center_x) ** 2 + (y - center_y) ** 2) ** 0.5
                score -= 0.01 * dist
                
                # Malus pour le bord (sauf en fin de partie)
                if self._move_count < 50 and (x == 0 or x == size - 1 or y == 0 or y == size - 1):
                    score -= 0.05
            else:
                enemy_stones += 1
        
        # Contrôle du territoire (cases vides)
        territory_control = self._estimate_territory_control(board)
        score += territory_control * 0.5
        
        # Différence de pierres (avec un petit poids)
        stone_diff = (my_stones - enemy_stones) / (my_stones + enemy_stones + 1)  # +1 pour éviter division par 0
        score += stone_diff * 0.1
        
        return score

    def _get_neighbors(self, board, pos):
        """Retourne les positions voisines d'une position donnée."""
        size = 8  # La taille du plateau Go est fixe à 8x8
        x, y = divmod(pos, size)
        neighbors = []
        
        # Voisin du haut
        if x > 0:
            neighbors.append(pos - size)
        # Voisin du bas
        if x < size - 1:
            neighbors.append(pos + size)
        # Voisin de gauche
        if y > 0:
            neighbors.append(pos - 1)
        # Voisin de droite
        if y < size - 1:
            neighbors.append(pos + 1)
            
        return neighbors

    def _estimate_territory_control(self, board):
        """Estime la différence de contrôle du territoire."""
        my_influence = 0
        enemy_influence = 0
        size = 8  # La taille du plateau Go est fixe à 8x8
        
        # Pour chaque case vide
        for i in range(len(board)):
            if board[i] != Goban.Board._EMPTY:
                continue
                
            # Calculer la distance aux pierres les plus proches
            min_dist_my = float('inf')
            min_dist_enemy = float('inf')
            my_neighbors = 0
            enemy_neighbors = 0
            
            # Regarder les voisins immédiats d'abord
            neighbors = self._get_neighbors(board, i)
            for n in neighbors:
                if board[n] == self._mycolor:
                    my_neighbors += 1
                    min_dist_my = 1
                elif board[n] != Goban.Board._EMPTY:
                    enemy_neighbors += 1
                    min_dist_enemy = 1
            
            # Si un camp a plus de voisins, il contrôle cette case
            if my_neighbors > enemy_neighbors:
                my_influence += 1
            elif enemy_neighbors > my_neighbors:
                enemy_influence += 1
            elif my_neighbors > 0 and enemy_neighbors > 0:
                # Si égalité de voisins, on considère comme neutre
                pass
            else:
                # Pas de voisins directs, on fait une recherche plus large
                i_x, i_y = divmod(i, size)
                
                for x in range(size):
                    for y in range(size):
                        pos = x * size + y
                        if board[pos] == Goban.Board._EMPTY:
                            continue
                            
                        # Distance Manhattan
                        dist = abs(x - i_x) + abs(y - i_y)
                        
                        if board[pos] == self._mycolor:
                            min_dist_my = min(min_dist_my, dist)
                        else:
                            min_dist_enemy = min(min_dist_enemy, dist)
                
                # Attribution d'influence inversement proportionnelle à la distance
                if min_dist_my < min_dist_enemy:
                    my_influence += 0.5
                elif min_dist_enemy < min_dist_my:
                    enemy_influence += 0.5
        
        return my_influence - enemy_influence

    def playOpponentMove(self, move):
        """Gère un coup de l'adversaire."""
        print(f"[INFO] Opponent played {move}")
        self._board.push(Goban.Board.name_to_flat(move))
        self._moves_played += 1

    def newGame(self, color):
        """Initialise une nouvelle partie."""
        self._board = Goban.Board()
        self._mycolor = color
        self._move_count = 0
        self._moves_played = 0
        self._total_time_used = 0
        self._time_budget_factor = 1.0
        self._position_cache = {}
        print(f"[INFO] New game started as {'BLACK' if color == Goban.Board._BLACK else 'WHITE'}")

    def endGame(self, winner):
        """Gère la fin de partie."""
        if self._mycolor == winner:
            print(f"[GAME] I won! Total moves: {self._moves_played}, Time used: {self._total_time_used:.2f}s")
            # Mettre à jour l'estimation du nombre de coups pour les parties futures
            self._avg_moves_per_game = 0.8 * self._avg_moves_per_game + 0.2 * self._moves_played
        else:
            print(f"[GAME] I lost. Total moves: {self._moves_played}, Time used: {self._total_time_used:.2f}s")
            # Même mise à jour en cas de défaite
            self._avg_moves_per_game = 0.8 * self._avg_moves_per_game + 0.2 * self._moves_played
        print(f"[GAME] Updated average moves per game: {self._avg_moves_per_game:.1f}")