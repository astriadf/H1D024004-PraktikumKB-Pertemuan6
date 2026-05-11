# Import library
import numpy as np
import Backpropagation as b

# Inisialisasi input dan target
# Tabel kebenaran XOR (bipolar: 1 dan -1)
# XOR = Exclusive OR (output True hanya jika input berbeda)
# x1  x2  | target
#  1   1  |  -1    (True XOR True = False)
#  1  -1  |   1    (True XOR False = True)
# -1   1  |   1    (False XOR True = True)
# -1  -1  |  -1    (False XOR False = False)
X = np.array([[1, 1], [1, -1], [-1, 1], [-1, -1]])
t = np.array([[-1], [1], [1], [-1]])

# Pemanggilan model Backpropagation
# alpha=0.3: learning rate 30% (kecepatan pembelajaran)
# epoch=1000: maksimum 1000 iterasi pembelajaran
# target_error=0.001: berhenti jika SSE < 0.001 (akurasi tinggi)
model = b.Backpropagation(alpha=0.3, epoch=1000, target_error=0.001)
model.fit(X, t)     # Mulai proses pelatihan
