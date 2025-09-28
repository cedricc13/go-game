import sys
import Goban 
import importlib
import time

# Define here the players to load
classNames = ['myPlayercesar3', 'myPlayercesar4']

b = Goban.Board()

players = []
player1class = importlib.import_module(classNames[0])
player1 = player1class.myPlayer()
player1.newGame(Goban.Board._BLACK)
players.append(player1)

player2class = importlib.import_module(classNames[1])
player2 = player2class.myPlayer()
player2.newGame(Goban.Board._WHITE)
players.append(player2)

totalTime = [0,0] # total real time for each player
nextplayer = 0
nextplayercolor = Goban.Board._BLACK
nbmoves = 1

print("The game is setup with", player1.getPlayerName(), "playing BLACKS against", player2.getPlayerName(), "playing WHITE")
print("Engines loaded. Ready to go.")

while not b.is_game_over():
    print("\n" + "="*50)
    print(f"Move {nbmoves}")
    print("="*50)
    
    legals = b.legal_moves()
    print("Legal Moves:", [b.move_to_str(m) for m in legals])
    
    nbmoves += 1
    otherplayer = (nextplayer + 1) % 2
    othercolor = Goban.Board.flip(nextplayercolor)
    
    currentTime = time.time()
    move = players[nextplayer].getPlayerMove()
    totalTime[nextplayer] += time.time() - currentTime
    
    print(f"\nPlayer {nextplayercolor} {players[nextplayer].getPlayerName()} plays: {move}")
    
    if not Goban.Board.name_to_flat(move) in legals:
        print("Problem: illegal move")
        break
        
    b.push(Goban.Board.name_to_flat(move))
    players[otherplayer].playOpponentMove(move)
    
    print("\nCurrent board:")
    b.prettyPrint()
    
    nextplayer = otherplayer
    nextplayercolor = othercolor
    time.sleep(0.1)

print("\nThe game is over")
b.prettyPrint()
result = b.result()
print("Time:", totalTime)
print("GO Score:", b.final_go_score())
print("Winner:", "WHITE" if result == "1-0" else "BLACK" if result == "0-1" else "DEUCE") 