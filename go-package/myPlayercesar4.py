# -*- coding: utf-8 -*-
''' Improved version of myPlayerCesar3 with heuristics and move storage.
This player uses a minimax-like approach with CNN evaluations and additional heuristics.
'''

import time
import Goban
import torch
from random import choice
from playerInterface import *
from collections import defaultdict

from TPGO_utils import GoEval, situation_to_tensor, get_stone_positions

class myPlayer(PlayerInterface):
    def __init__(self):
        self._board = Goban.Board()
        self._mycolor = None
        self._opponent = None
        self._max_branches = 10
        self._max_depth = 4
        self._position_cache = {}
        self._time_limit = 20
        
        # Stockage des coups évalués
        self._evaluated_moves = defaultdict(list)  # {depth: [(move, score, heuristic_score), ...]}
        
        # Coups d'ouverture pré-définis
        self._opening_moves = [
            "C3", "F6",  # Points "hoshi"
            "F3", "C6",  # Points "hoshi" symétriques
            "E4", "D5",  # Centre du plateau
            "D4", "E5"   # Autres points centraux
        ]
        self._opening_index = 0
        self._is_opening_phase = True

        # Initialize CNN
        self._device = torch.device("mps" if torch.backends.mps.is_available() else "cpu")
        print(f"Using device: {self._device}")
        self._model = GoEval()
        self._model.load_state_dict(torch.load("GoGoDancer.pth", map_location=self._device))
        self._model.to(self._device)
        self._model.eval()

    def getPlayerName(self):
        return "CNN MiniMax Player with Heuristics"

    def _evaluate_liberties_heuristic(self, board, move):
        """Évalue un coup en fonction des libertés qu'il crée ou menace."""
        if move == "PASS":
            return 0.0
            
        # Créer une copie du plateau pour simuler le coup
        board_copy = Goban.Board(board)
        flat_move = Goban.Board.name_to_flat(move)
        board_copy.push(flat_move)
        
        # Calculer les libertés pour notre couleur
        my_liberties = 0
        opponent_liberties = 0
        
        # Vérifier les libertés autour du coup joué
        for neighbor in board_copy._get_neighbors(flat_move):
            if board_copy._board[neighbor] == self._mycolor:
                my_liberties += 1
            elif board_copy._board[neighbor] == self._opponent:
                opponent_liberties += 1
                
        # Bonus pour les coups qui créent des libertés pour nous
        liberty_score = my_liberties * 0.2
        
        # Bonus pour les coups qui réduisent les libertés de l'adversaire
        liberty_score += (4 - opponent_liberties) * 0.1
        
        return liberty_score

    def _choose_best_move_with_search(self, current_depth=None):
        """Sélectionne le meilleur coup en utilisant une recherche récursive minimax avec élagage alpha-beta."""
        depth = current_depth or self._max_depth
        print(f"Starting search with depth={depth} and branching={self._max_branches}")
        legal_moves = self._board.legal_moves()
        if not legal_moves:
            print("No legal moves available")
            return None, 0.0

        start_time = time.time()
        
        # Pour une profondeur de 1, évaluer directement tous les coups
        if depth == 1:
            move_scores = []
            for move in legal_moves:
                board_copy = Goban.Board(self._board)
                board_copy.push(move)
                score = self._evaluate_position(board_copy)
                move_scores.append((move, score))
            
            # Retourner le meilleur coup
            best_move, best_score = max(move_scores, key=lambda x: x[1])
            return best_move, best_score
        
        # Pour une profondeur supérieure, utiliser minimax avec élagage alpha-beta
        else:
            # Évaluer d'abord tous les coups pour les trier
            move_scores = []
            for move in legal_moves:
                board_copy = Goban.Board(self._board)
                board_copy.push(move)
                score = self._evaluate_position(board_copy)
                move_scores.append((move, score))
            
            # Trier les coups par score et prendre les N meilleurs
            move_scores.sort(key=lambda x: x[1], reverse=True)
            best_moves = move_scores[:self._max_branches]
            
            print(f"Top {len(best_moves)} moves after initial evaluation:")
            for move, score in best_moves:
                print(f"  {self._board.move_to_str(move)}: {score:.4f}")
            
            # Utiliser alpha-beta pour la recherche approfondie
            best_move = None
            best_score = -float("inf")
            alpha = -float("inf")
            beta = float("inf")
            
            # Explorer les meilleurs coups d'abord
            for move, initial_score in best_moves:
                board_copy = Goban.Board(self._board)
                board_copy.push(move)
                
                if board_copy.is_game_over():
                    result = board_copy.result()
                    if (result == "0-1" and self._mycolor == Goban.Board._BLACK) or \
                       (result == "1-0" and self._mycolor == Goban.Board._WHITE):
                        return move, 1.0
                
                score = self._minimax(board_copy, depth - 1, alpha, beta, False)
                
                # Appliquer l'heuristique des libertés
                move_str = self._board.move_to_str(move)
                heuristic_score = self._evaluate_liberties_heuristic(self._board, move_str)
                adjusted_score = score + heuristic_score
                
                # Stocker le coup avec ses scores
                self._evaluated_moves[depth].append((move, score, heuristic_score, adjusted_score))
                
                if adjusted_score > best_score:
                    best_score = adjusted_score
                    best_move = move
                
                alpha = max(alpha, best_score)
                
                print(f"Move {self._board.move_to_str(move)}: initial={initial_score:.4f}, minimax={score:.4f}, heuristic={heuristic_score:.4f}, final={adjusted_score:.4f}")
                
                if time.time() - start_time > self._time_limit * 0.8:
                    print("Time limit reached, stopping search")
                    break
            
            if best_move is None:
                print("Search failed to find a good move, falling back to initial evaluation")
                best_move, best_score = best_moves[0]
            
            # Trier et afficher les coups évalués
            self._evaluated_moves[depth].sort(key=lambda x: x[3], reverse=True)
            print("\nEvaluated moves with heuristics:")
            for move, score, heuristic, final in self._evaluated_moves[depth][:5]:
                print(f"  {self._board.move_to_str(move)}: base={score:.4f}, heuristic={heuristic:.4f}, final={final:.4f}")
            
            return best_move, best_score

    def _minimax(self, board, depth, alpha, beta, maximizing_player):
        """Implémentation de l'algorithme minimax avec élagage alpha-beta."""
        if depth == 0 or board.is_game_over() or not board.legal_moves():
            return self._evaluate_position(board, from_opponent_perspective=(not maximizing_player))
        
        if maximizing_player:
            max_eval = -float("inf")
            legal_moves = board.legal_moves()
            
            move_scores = []
            for move in legal_moves:
                board_copy = Goban.Board(board)
                board_copy.push(move)
                score = self._evaluate_position(board_copy)
                move_scores.append((move, score))
            
            move_scores.sort(key=lambda x: x[1], reverse=True)
            best_moves = move_scores[:self._max_branches]
            
            for move, _ in best_moves:
                board_copy = Goban.Board(board)
                board_copy.push(move)
                eval_score = self._minimax(board_copy, depth - 1, alpha, beta, False)
                max_eval = max(max_eval, eval_score)
                alpha = max(alpha, eval_score)
                if beta <= alpha:
                    break
            
            return max_eval
        
        else:
            min_eval = float("inf")
            legal_moves = board.legal_moves()
            
            move_scores = []
            for move in legal_moves:
                board_copy = Goban.Board(board)
                board_copy.push(move)
                score = self._evaluate_position(board_copy, from_opponent_perspective=True)
                move_scores.append((move, score))
            
            move_scores.sort(key=lambda x: x[1], reverse=True)
            best_moves = move_scores[:self._max_branches]
            
            for move, _ in best_moves:
                board_copy = Goban.Board(board)
                board_copy.push(move)
                eval_score = self._minimax(board_copy, depth - 1, alpha, beta, True)
                min_eval = min(min_eval, eval_score)
                beta = min(beta, eval_score)
                if beta <= alpha:
                    break
            
            return min_eval

    def _evaluate_position(self, board, from_opponent_perspective=False):
        """Évalue une position avec le CNN."""
        board_hash = str(board)
        if board_hash in self._position_cache:
            score = self._position_cache[board_hash]
            return 1.0 - score if from_opponent_perspective else score
        
        black = get_stone_positions(board, Goban.Board._BLACK)
        white = get_stone_positions(board, Goban.Board._WHITE)

        tensor = situation_to_tensor(black, white).unsqueeze(0).to(self._device)
        with torch.no_grad():
            winrate_black = self._model(tensor).item()

        my_perspective_score = winrate_black if self._mycolor == Goban.Board._BLACK else 1 - winrate_black
        self._position_cache[board_hash] = my_perspective_score
        
        return 1.0 - my_perspective_score if from_opponent_perspective else my_perspective_score

    def getPlayerMove(self):
        if self._board.is_game_over():
            print("Referee told me to play but the game is over!")
            return "PASS" 
        
        print(f"[DEBUG] Opening phase: {self._is_opening_phase}, opening_index: {self._opening_index}")
        
        if self._is_opening_phase and self._opening_index < 4:
            print("Opening phase, attempting to play pre-defined move")
            opening_move = self._play_opening_move()
            print(f"[DEBUG] After _play_opening_move: opening_index={self._opening_index}, is_opening_phase={self._is_opening_phase}")
            
            if opening_move:
                print(f"Instantly playing opening move {opening_move} without calculation")
                flat_move = Goban.Board.name_to_flat(opening_move)
                self._board.push(flat_move)

                if self._opening_index >= 4:
                    self._is_opening_phase = False
                    print(f"[DEBUG] Exiting opening phase after playing 4 moves")
                else:
                    print(f"[DEBUG] Still in opening phase, {4 - self._opening_index} moves remaining")

                return opening_move
            print(f"[DEBUG] No opening move played, is_opening_phase={self._is_opening_phase}")
        
        print("[DEBUG] Using minimax search")
        try:
            start_time = time.time()
            move, score = self._iterative_deepening_search()
            end_time = time.time()
            
            if move not in self._board.legal_moves():
                print(f"Warning: Suggested move {self._board.move_to_str(move)} is illegal, falling back to random legal move")
                move = choice(self._board.legal_moves())
            
            print(f"I am playing {self._board.move_to_str(move)} with score: {score:.4f} (took {end_time - start_time:.2f}s)")
            self._board.push(move)
            return Goban.Board.flat_to_name(move)
        except Exception as e:
            print(f"Error in move selection: {e}")
            import traceback
            traceback.print_exc()
            
            legal_moves = self._board.legal_moves()
            if legal_moves:
                move = choice(legal_moves)
                self._board.push(move)
                return Goban.Board.flat_to_name(move)
            else:
                return "PASS"

    def _play_opening_move(self):
        """Essaye de jouer un coup d'ouverture si disponible."""
        legal_moves = self._board.legal_moves()
        print(f"[DEBUG] _play_opening_move: legal_moves={len(legal_moves)}, opening_index={self._opening_index}")
        
        while self._opening_index < len(self._opening_moves):
            move = self._opening_moves[self._opening_index]
            flat = Goban.Board.name_to_flat(move)
            if flat in legal_moves:
                self._opening_index += 1
                return move
            else:
                print(f"[DEBUG] Opening move {move} not legal, skipping")
                self._opening_index += 1

        self._is_opening_phase = False
        print("[DEBUG] No more legal opening moves, exiting opening phase")
        return None

    def playOpponentMove(self, move):
        print("Opponent played ", move)
        self._board.push(Goban.Board.name_to_flat(move)) 
        
        if self._is_opening_phase and self._opening_index < 4:
            try:
                idx = self._opening_moves.index(move)
                if idx >= self._opening_index:
                    print(f"[DEBUG] Opponent played our opening move {move}, skipping")
                    if self._opening_index >= 4:
                        self._is_opening_phase = False
                        print(f"[DEBUG] Ending opening phase after opponent move")
            except ValueError:
                print(f"[DEBUG] Opponent move {move} not in opening sequence")

    def newGame(self, color):
        self._mycolor = color
        self._opponent = Goban.Board.flip(color)
        self._board = Goban.Board()
        self._position_cache = {}
        self._opening_index = 0
        self._is_opening_phase = True
        self._evaluated_moves.clear()  # Clear evaluated moves for new game
        
        print(f"[DEBUG] Starting new game as {'Black' if color == Goban.Board._BLACK else 'White'}")
        print(f"[DEBUG] Opening sequence: {self._opening_moves}")
        
        if color == Goban.Board._WHITE:
            self._opening_index = 1
            print(f"[DEBUG] Playing as White, skipping first opening move")

    def endGame(self, winner):
        if self._mycolor == winner:
            print("I won!!!")
        else:
            print("I lost :(!!") 

    def _iterative_deepening_search(self):
        """Effectue une recherche par approfondissement itératif pour optimiser le temps de calcul."""
        start_time = time.time()
        best_move = None
        best_score = -float("inf")
        
        # Commencer par une évaluation simple
        legal_moves = self._board.legal_moves()
        if not legal_moves:
            print("No legal moves available")
            return None, 0.0
        
        # Évaluer tous les coups pour avoir une solution de repli
        initial_moves = []
        for move in legal_moves:
            board_copy = Goban.Board(self._board)
            board_copy.push(move)
            score = self._evaluate_position(board_copy)
            initial_moves.append((move, score))
        
        # Trier et conserver les meilleurs coups
        initial_moves.sort(key=lambda x: x[1], reverse=True)
        current_best_move, current_best_score = initial_moves[0]
        
        # Profondeur initiale
        for depth in range(1, self._max_depth + 1):
            print(f"Starting search at depth {depth}")
            try:
                move, score = self._choose_best_move_with_search(depth)
                if move is not None:
                    current_best_move = move
                    current_best_score = score
                    print(f"Depth {depth} completed, best move: {self._board.move_to_str(move)} with score {score:.4f}")
                else:
                    print(f"Depth {depth} search failed, keeping previous best move")
            except Exception as e:
                print(f"Error during depth {depth} search: {e}")
                break
            
            # Vérifier le temps restant pour la prochaine itération
            elapsed_time = time.time() - start_time
            if elapsed_time > self._time_limit * 0.95:  # Utiliser 95% du temps maximum
                print(f"Time limit approaching ({elapsed_time:.2f}s), stopping at depth {depth}")
                break
        
        return current_best_move, current_best_score 