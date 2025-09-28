import importlib
import Goban

# Import dynamique des deux joueurs
cesar_module = importlib.import_module("myPlayercesar")
montecarlo_module = importlib.import_module("myPlayermontecarlo")

Player1 = cesar_module.myPlayer  # Noir
Player2 = montecarlo_module.myPlayer  # Blanc

# Initialisation des joueurs
player_black = Player1()
player_white = Player2()

# Initialisation du plateau
board = Goban.Board()
player_black.newGame(Goban.Board._BLACK)
player_white.newGame(Goban.Board._WHITE)

players = [player_black, player_white]
colors = [Goban.Board._BLACK, Goban.Board._WHITE]

current_player = 0
move_history = []

while not board.is_game_over():
    player = players[current_player]
    move = player.getPlayerMove()
    move_history.append(move)
    if move != "PASS":
        board.push(Goban.Board.name_to_flat(move))
    else:
        board.push(board.PASS)
    # Informer l'autre joueur du coup joué
    players[1 - current_player].playOpponentMove(move)
    current_player = 1 - current_player

print("Game over!")
print("Moves played:", move_history)
winner = board.result()
print("Winner:", "Black" if winner == "1-0" else "White" if winner == "0-1" else "Draw")

# Appeler endGame pour chaque joueur
player_black.endGame(Goban.Board._BLACK if winner == "1-0" else Goban.Board._WHITE if winner == "0-1" else None)
player_white.endGame(Goban.Board._BLACK if winner == "1-0" else Goban.Board._WHITE if winner == "0-1" else None)