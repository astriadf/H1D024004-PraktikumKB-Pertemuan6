# Import library
import numpy as np
import Perceptron as p

# Inisialisasi input dan target
# Tabel kebenaran OR (bipolar: 1 dan -1)
# x1  x2  | target
#  1   1  |   1    (True OR True = True)
#  1  -1  |   1    (True OR False = True)
# -1   1  |   1    (False OR True = True)
# -1  -1  |  -1    (False OR False = False)
X = np.array([[1,1], [1,-1], [-1,1], [-1,-1]])
t = np.array([[1], [1], [1], [-1]])

# Pemanggilan model Perceptron
# alpha=0.1: learning rate 10% (kecepatan pembelajaran)
# epoch=10: maksimum 10 iterasi pembelajaran
model = p.Perceptron(alpha=0.1, epoch=10)
model.fit(X, t)         # Mulai proses pelatihan
