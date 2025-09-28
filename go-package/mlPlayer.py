# -*- coding: utf-8 -*-
''' This is the file you have to modify for the tournament. Your default AI player must be called by this module, in the
myPlayer class.

Right now, this class contains the copy of the randomPlayer. But you have to change this!
'''

import time
import Goban 
from random import choice
from playerInterface import *
import torch
import numpy as np
import torch.nn as nn
import torch.nn.functional as F


if torch.cuda.is_available():
    device = torch.device('cuda')
elif torch.backends.mps.is_available():
    device = torch.device('mps')
else:
    device = torch.device('cpu')

class Go(nn.Module):
    def __init__(self):
        super(Go, self).__init__()
        self.conv1 = nn.Conv2d(3, 18, 3, padding=1)
        self.bn1 = nn.BatchNorm2d(18)

        self.conv2 = nn.Conv2d(18, 48, 3, padding=1)
        self.bn2 = nn.BatchNorm2d(48)

        self.flatten = nn.Flatten()

        self.fc1 = nn.Linear(48 * 8 * 8, 1000)
        self.bn3 = nn.BatchNorm1d(1000)
        self.dropout1 = nn.Dropout(p=0.3)

        self.fc2 = nn.Linear(1000, 200)
        self.bn4 = nn.BatchNorm1d(200)
        self.dropout2 = nn.Dropout(p=0.3)

        self.fc3 = nn.Linear(200, 10)
        self.fc4 = nn.Linear(10, 1)

    def forward(self, x):
        x = F.relu(self.bn1(self.conv1(x)))
        x = F.relu(self.bn2(self.conv2(x)))
        x = self.flatten(x)

        x = self.dropout1(F.relu(self.bn3(self.fc1(x))))
        x = self.dropout2(F.relu(self.bn4(self.fc2(x))))
        x = F.relu(self.fc3(x))
        output = torch.sigmoid(self.fc4(x))
        return output.squeeze(1)

model = Go().to(device)
model.load_state_dict(torch.load("mon_modele.pth", map_location=device))

class myPlayer(PlayerInterface):
    ''' Example of a random player for the go. The only tricky part is to be able to handle
    the internal representation of moves given by legal_moves() and used by push() and 
    to translate them to the GO-move strings "A1", ..., "J8", "PASS". Easy!

    '''

    def __init__(self):
        self._board = Goban.Board()
        self._mycolor = None

    def getPlayerName(self):
        return "ML Player"

    def getPlayerMove(self):
        if self._board.is_game_over():
            print("Referee told me to play but the game is over!")
            return "PASS" 
        moves = self._board.legal_moves()
        best_move = moves[0]
        if self._mycolor == Goban.Board._BLACK:
            best_value = 100000
        else:
            best_value = -100000
        for move in moves:
            self._board.push(move)
            white_board, black_board = get_boards(self._board)
            if self._mycolor == Goban.Board._BLACK:
                player_board = np.zeros((8, 8), dtype=np.float32)
            else:
                player_board = np.ones((8, 8), dtype=np.float32)
            board = np.stack((white_board, black_board, player_board), axis=0)
            board = torch.from_numpy(board).unsqueeze(0).to(device)
            model.eval()
            with torch.no_grad():
                value = model(board)
                print("Value of move ", self._board.move_to_str(move), " is ", value.item())
            if self._mycolor == Goban.Board._WHITE:
                if value > best_value:
                    best_value = value
                    best_move = move
            else:
                if value < best_value:
                    best_value = value
                    best_move = move
            self._board.pop()
        self._board.push(best_move)
        # New here: allows to consider internal representations of moves
        print("I am playing ", self._board.move_to_str(best_move))
        print("My current board :")
        self._board.prettyPrint()
        # move is an internal representation. To communicate with the interface I need to change if to a string
        return Goban.Board.flat_to_name(best_move) 


    def playOpponentMove(self, move):
        print("Opponent played ", move) # New here
        # the board needs an internal represetation to push the move.  Not a string
        self._board.push(Goban.Board.name_to_flat(move)) 

    def newGame(self, color):
        self._mycolor = color
        self._opponent = Goban.Board.flip(color)

    def endGame(self, winner):
        if self._mycolor == winner:
            print("I won!!!")
        else:
            print("I lost :(!!")

def get_boards(board_obj):
    white_board = np.zeros((8, 8), dtype=np.float32)
    black_board = np.zeros((8, 8), dtype=np.float32)
    for l in range(8): 
        for c in range(8): 
            y = 8 - l - 1
            index = board_obj.flatten((c, y))
            p = board_obj._board[index]
            if p == board_obj._WHITE:
                white_board[l, c] = 1
            elif p == board_obj._BLACK:
                black_board[l, c] = 1
    return white_board, black_board


