
import torch
import torch.nn as nn
import torch.nn.functional as F
import Goban

# on va faire un NN convolutionnel inspiré de LeNet pour MNiST, mais sans les Pooling car on perdrait de l'informatio sur les plateaux. 
class GoEval(nn.Module):
    def __init__(self):
        super(GoEval, self).__init__()
        
        # 3 couches convolutionnelles (3, 8, 8) -> (32, 8, 8), (32, 8, 8) -> (64, 8, 8), (64, 8, 8) -> (128, 8, 8)
        self.conv1 = nn.Conv2d(3, 32, kernel_size=3, padding=1)
        self.bn1 = nn.BatchNorm2d(32)
        
        self.conv2 = nn.Conv2d(32, 64, kernel_size=3, padding=1)
        self.bn2 = nn.BatchNorm2d(64)
        
        self.conv3 = nn.Conv2d(64, 128, kernel_size=3, padding=1)
        self.bn3 = nn.BatchNorm2d(128)
        
        # 3 couches de neurones fully connected 
        self.fc1 = nn.Linear(128 * 8 * 8, 256)
        self.dropout1 = nn.Dropout(p=0.1)
        
        self.fc_mid = nn.Linear(256, 128)  # j'ajoute cette couche 
        self.dropout2 = nn.Dropout(p=0.1) # avec son dropout 
        
        self.fc2 = nn.Linear(128, 1)  # Sortie (probabilité)
    
    def forward(self, x):
        # On utilise ReLu pour l'instant on verra ensuite si ya besoin de changer
        x = F.relu(self.bn1(self.conv1(x)))
        x = F.relu(self.bn2(self.conv2(x)))
        x = F.relu(self.bn3(self.conv3(x)))
        
        # Il faut applatir les tenseur en sortie de la couche conv3 pour que ca rentre dans les couches fully connected
        x = x.view(x.size(0), -1)
        
        # Relu aussi pour les la couche de neurone
        x = F.relu(self.fc1(x))
        x = self.dropout1(x)
        x = F.relu(self.fc_mid(x))
        x = self.dropout2(x)
        x = torch.sigmoid(self.fc2(x))  # Sigmoide en sortie pour avoir une probablité dans [0, 1]
        
        return x
    
    

    
model = GoEval()



import torch

def name_to_coord(s):
    indexLetters = {'A':0, 'B':1, 'C':2, 'D':3, 'E':4, 'F':5, 'G':6, 'H':7}
    col = indexLetters[s[0]]
    lin = int(s[1:]) - 1
    return col, lin

def situation_to_tensor(black_stones, white_stones): 
    tensor = torch.zeros((3, 8, 8), dtype=torch.float32)
    for pos in black_stones:
        x, y = name_to_coord(pos)
        tensor[0, y, x] = 1.0
    for pos in white_stones:
        x, y = name_to_coord(pos)
        tensor[1, y, x] = 1.0
    tensor[2] = 1.0 - (tensor[0] + tensor[1])
    return tensor

def get_stone_positions(board, color):
    positions = []
    for idx in range(len(board)):
        if board[idx] == color:
            positions.append(Goban.Board.flat_to_name(idx))
    return positions

