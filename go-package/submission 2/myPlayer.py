# -*- coding: utf-8 -*-
''' IA de Go utilisant un CNN pour l'évaluation et minimax pour la recherche.
Cette implémentation utilise :
- Un réseau de neurones convolutif pour l'évaluation des positions
- L'algorithme minimax avec élagage alpha-beta
- Une recherche par approfondissement itératif
- Des coups d'ouverture pré-définis
'''

import time
import Goban
import torch
from random import choice
from playerInterface import *

from TPGO_utils import GoEval, situation_to_tensor, get_stone_positions

class myPlayer(PlayerInterface):
    def __init__(self):
        self._board = Goban.Board()
        self._mycolor = None
        self._opponent = None
        self._max_branches = 10  # Nombre de branches explorées
        self._max_depth = 4      # Profondeur maximale de recherche
        self._position_cache = {}  # Cache des positions évaluées
        self._time_limit = 20    # Temps maximum par coup en secondes
        
        # Coups d'ouverture pré-définis pour le plateau 8x8
        self._opening_moves = [
            "C3", "F6",  # Points "hoshi"
            "F3", "C6",  # Points "hoshi" symétriques
            "E4", "D5",  # Centre du plateau
            "D4", "E5"   # Autres points centraux
        ]
        self._opening_index = 0
        self._is_opening_phase = True

        # Initialisation du CNN
        self._device = torch.device("mps" if torch.backends.mps.is_available() else "cpu")
        print(f"Using device: {self._device}")
        self._model = GoEval()
        self._model.load_state_dict(torch.load("GoGoDancer.pth", map_location=self._device))
        self._model.to(self._device)
        self._model.eval()

    def getPlayerName(self):
        return "CNN MiniMax Player"

    def _iterative_deepening_search(self):
        """Recherche par approfondissement itératif."""
        start_time = time.time()
        best_move = None
        best_score = -float("inf")
        
        legal_moves = self._board.legal_moves()
        if not legal_moves:
            return None, 0.0
        
        # Évaluation initiale de tous les coups
        initial_moves = []
        for move in legal_moves:
            board_copy = Goban.Board(self._board)
            board_copy.push(move)
            score = self._evaluate_position(board_copy)
            initial_moves.append((move, score))
        
        initial_moves.sort(key=lambda x: x[1], reverse=True)
        current_best_move, current_best_score = initial_moves[0]
        
        # Recherche itérative en augmentant la profondeur
        for depth in range(1, self._max_depth + 1):
            print(f"Starting search at depth {depth}")
            try:
                move, score = self._choose_best_move_with_search(depth)
                if move is not None:
                    current_best_move = move
                    current_best_score = score
                    print(f"Depth {depth} completed, best move: {self._board.move_to_str(move)} with score {score:.4f}")
            except Exception as e:
                print(f"Error during depth {depth} search: {e}")
                break
            
            if time.time() - start_time > self._time_limit * 0.95:
                print(f"Time limit approaching, stopping at depth {depth}")
                break
        
        return current_best_move, current_best_score

    def _choose_best_move_with_search(self, current_depth=None):
        """Sélectionne le meilleur coup avec minimax et élagage alpha-beta."""
        depth = current_depth or self._max_depth
        legal_moves = self._board.legal_moves()
        if not legal_moves:
            return None, 0.0

        start_time = time.time()  # Ajout de la variable start_time

        # Évaluation initiale des coups
        move_scores = []
        for move in legal_moves:
            board_copy = Goban.Board(self._board)
            board_copy.push(move)
            score = self._evaluate_position(board_copy)
            move_scores.append((move, score))
        
        move_scores.sort(key=lambda x: x[1], reverse=True)
        best_moves = move_scores[:self._max_branches]
        
        # Recherche minimax avec élagage alpha-beta
        best_move = None
        best_score = -float("inf")
        alpha = -float("inf")
        beta = float("inf")
        
        for move, initial_score in best_moves:
            board_copy = Goban.Board(self._board)
            board_copy.push(move)
            
            if board_copy.is_game_over():
                result = board_copy.result()
                if (result == "0-1" and self._mycolor == Goban.Board._BLACK) or \
                   (result == "1-0" and self._mycolor == Goban.Board._WHITE):
                    return move, 1.0
            
            score = self._minimax(board_copy, depth - 1, alpha, beta, False)
            
            if score > best_score:
                best_score = score
                best_move = move
            
            alpha = max(alpha, best_score)
            
            print(f"Move {self._board.move_to_str(move)}: initial={initial_score:.4f}, minimax={score:.4f}")
            
            if time.time() - start_time > self._time_limit * 0.8:
                print("Time limit reached, stopping search")
                break
        
        if best_move is None:
            best_move, best_score = best_moves[0]
        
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
            return "PASS" 
        
        # Phase d'ouverture
        if self._is_opening_phase and self._opening_index < 4:
            opening_move = self._play_opening_move()
            if opening_move:
                flat_move = Goban.Board.name_to_flat(opening_move)
                self._board.push(flat_move)
                if self._opening_index >= 4:
                    self._is_opening_phase = False
                return opening_move
        
        # Recherche minimax
        try:
            start_time = time.time()
            move, score = self._iterative_deepening_search()
            end_time = time.time()
            
            if move not in self._board.legal_moves():
                move = choice(self._board.legal_moves())
            
            print(f"Playing {self._board.move_to_str(move)} with score: {score:.4f} (took {end_time - start_time:.2f}s)")
            self._board.push(move)
            return Goban.Board.flat_to_name(move)
        except Exception as e:
            print(f"Error in move selection: {e}")
            legal_moves = self._board.legal_moves()
            if legal_moves:
                move = choice(legal_moves)
                self._board.push(move)
                return Goban.Board.flat_to_name(move)
            return "PASS"

    def _play_opening_move(self):
        """Joue un coup d'ouverture pré-défini si possible."""
        legal_moves = self._board.legal_moves()
        
        while self._opening_index < len(self._opening_moves):
            move = self._opening_moves[self._opening_index]
            flat = Goban.Board.name_to_flat(move)
            if flat in legal_moves:
                self._opening_index += 1
                return move
            else:
                self._opening_index += 1

        self._is_opening_phase = False
        return None

    def playOpponentMove(self, move):
        self._board.push(Goban.Board.name_to_flat(move)) 
        
        if self._is_opening_phase and self._opening_index < 4:
            try:
                idx = self._opening_moves.index(move)
                if idx >= self._opening_index:
                    if self._opening_index >= 4:
                        self._is_opening_phase = False
            except ValueError:
                pass

    def newGame(self, color):
        self._mycolor = color
        self._opponent = Goban.Board.flip(color)
        self._board = Goban.Board()
        self._position_cache = {}
        self._opening_index = 0
        self._is_opening_phase = True
        
        if color == Goban.Board._WHITE:
            self._opening_index = 1

    def endGame(self, winner):
        if self._mycolor == winner:
            print("I won!!!")
        else:
            print("I lost :(!!")



