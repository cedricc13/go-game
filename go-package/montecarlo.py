# montecarlo.py

import copy
import torch
import Goban  # fournie par le TP
from TPGO_utils import GoEval, situation_to_tensor  # idem

@torch.no_grad()
def simulate_with_cnn(board, model, device):
    """
    ÉTAPE 1 – Simulation d’un coup : le plateau est cloné, un coup est joué,
    et la situation est évaluée par le CNN.
    """
    # Obtenir les positions actuelles des pierres
    black = [Goban.Board.flat_to_name(p) for p in board.get_stone_positions(Goban.Board.BLACK)]
    white = [Goban.Board.flat_to_name(p) for p in board.get_stone_positions(Goban.Board.WHITE)]

    # Transformer la situation en tenseur compatible avec le modèle
    tensor = situation_to_tensor(black, white).unsqueeze(0).to(device)

    # Prédiction par le CNN : donne P(victoire noir)
    prediction = model(tensor).item()
    return prediction  # entre 0.0 et 1.0


def cnn_guided_best_move(board, color, model, device):
    """
    ÉTAPE 2 – Parcours de tous les coups légaux,
    simulation par CNN, et sélection du meilleur coup.
    """
    legal_moves = board.legal_moves()
    best_move = None
    best_score = -1 if color == Goban.Board.BLACK else 2  # noir veut max, blanc veut min

    for move in legal_moves:
        # Copier le plateau et jouer le coup
        board_copy = copy.deepcopy(board)
        board_copy.push(move)

        # Évaluer la position résultante
        win_prob_black = simulate_with_cnn(board_copy, model, device)

        # Score selon qui joue
        score = win_prob_black if color == Goban.Board.BLACK else 1 - win_prob_black

        if (color == Goban.Board.BLACK and score > best_score) or \
           (color == Goban.Board.WHITE and score < best_score):
            best_score = score
            best_move = move

    return best_move, best_score
