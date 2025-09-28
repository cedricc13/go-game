# -*- coding: utf-8 -*-
''' This is the file you have to modify for the tournament. Your default AI player must be called by this module, in the
myPlayer class.

Right now, this class contains the copy of the randomPlayer. But you have to change this!
'''

import time
import Goban
import torch
from random import choice
from playerInterface import *

from TPGO_utils import GoEval, situation_to_tensor, get_stone_positions

class myPlayer(PlayerInterface):
    ''' Example of a random player for the go. The only tricky part is to be able to handle
    the internal representation of moves given by legal_moves() and used by push() and 
    to translate them to the GO-move strings "A1", ..., "J8", "PASS". Easy!

    '''

    def __init__(self):
        self._board = Goban.Board()
        self._mycolor = None
        self._opponent = None

        self._device = torch.device("mps" if torch.backends.mps.is_available() else "cpu")
        self._model = GoEval()
        self._model.load_state_dict(torch.load("GoGoDancer.pth", map_location=self._device))
        self._model.to(self._device)
        self._model.eval()

    def getPlayerName(self):
        return "CNN MonteCarlo Player"

    def getPlayerMove(self):
        if self._board.is_game_over():
            print("Referee told me to play but the game is over!")
            return "PASS" 
        
        try:
            move, score = self._choose_best_move()
            # Vérification que le coup est légal
            if move not in self._board.legal_moves():
                print(f"Warning: Suggested move {self._board.move_to_str(move)} is illegal, falling back to random legal move")
                move = choice(self._board.legal_moves())
            
            print(f"I am playing {self._board.move_to_str(move)} with predicted winrate: {score:.4f}")
            self._board.push(move)  # Mettre à jour le board interne
            return Goban.Board.flat_to_name(move)
        except Exception as e:
            print(f"Error in move selection: {e}")
            # En cas d'erreur, on joue un coup légal aléatoire
            legal_moves = self._board.legal_moves()
            if legal_moves:
                move = choice(legal_moves)
                self._board.push(move)
                return Goban.Board.flat_to_name(move)
            else:
                return "PASS"

    def _choose_best_move(self):
        legal_moves = self._board.legal_moves()
        if not legal_moves:
            print("No legal moves available")
            return None, 0.0

        best_move = None
        best_score = -1  # on maximise un score entre 0 et 1

        for move in legal_moves:
            board_copy = Goban.Board(self._board)
            board_copy.push(move)

            black = get_stone_positions(board_copy, Goban.Board._BLACK)
            white = get_stone_positions(board_copy, Goban.Board._WHITE)

            tensor = situation_to_tensor(black, white).unsqueeze(0).to(self._device)
            with torch.no_grad():
                winrate_black = self._model(tensor).item()

            # si je suis blanc je veux minimiser P(noir gagne) donc maximise 1 - P(noir)
            score = winrate_black if self._mycolor == Goban.Board._BLACK else 1 - winrate_black

            if score > best_score:
                best_score = score
                best_move = move

        if best_move is None:
            print("Warning: No best move found, selecting random legal move")
            best_move = choice(legal_moves)
            best_score = 0.5  # Score neutre pour un coup aléatoire

        return best_move, best_score

    def playOpponentMove(self, move):
        print("Opponent played ", move) # New here
        # the board needs an internal represetation to push the move.  Not a string
        self._board.push(Goban.Board.name_to_flat(move)) 

    def newGame(self, color):
        self._mycolor = color
        self._opponent = Goban.Board.flip(color)

    def endGame(self, winner):
        if self._mycolor == winner:
            print("I won!!!")
        else:
            print("I lost :(!!")



