# Import library
import numpy as np
import matplotlib.pyplot as plt

# Buat kelas Perceptron
class Perceptron:
    # Simpan learning rate dan max epoch dalam konstruktor
    def __init__(self, alpha=0.1, epoch=10):
        self.alpha = alpha              # Learning rate: kecepatan pembelajaran model (0.1 = 10%)
        self.epoch = epoch              # Maksimum iterasi pelatihan yang akan dilakukan

    # Fungsi menghitung nilai y_in atau net
    # Rumus: y_in = b + Σ(x_i * w_i)
    # Menghitung weighted sum dari input dan bobot ditambah bias
    def weighted_sum(self, X):
        return np.dot(X, self.w_[1:]) + self.w_[0]      # w_[1:] = bobot, w_[0] = bias
        
    # Fungsi menerapkan fungsi aktivasi bipolar
    # Menghasilkan output: 1 jika y_in >= 0, atau -1 jika y_in < 0
    # Fungsi ini mengklasifikasikan hasil ke dalam 2 kelas (bipolar: -1 atau 1)
    def predict(self, X):
        return np.where(self.weighted_sum(X) >= 0.0, 1, -1)

    # Fungsi membuat simulasi garis pemisah data
    # Decision boundary adalah garis yang memisahkan 2 kelas data
    # Visualisasi ini membantu melihat apakah model sudah bisa memisahkan data dengan benar
    def plot_decision_boundary(self, X, t, epoch):
        # Membuat titik data input
        # Warna titik berdasarkan target (biru untuk -1, merah untuk 1)
        plt.scatter(X[:, 0], X[:, 1], c=t.ravel(), marker='o', edgecolors='k', cmap=plt.cm.RdYlBu)

        # Menentukan limit tampilan bidang grafik
        x_min, x_max = X[:, 0].min() - 1, X[:, 0].max() + 1
        y_min, y_max = X[:, 1].min() - 1, X[:, 1].max() + 1

        # Membuat garis pemisah
        # Rumus garis: w1*x1 + w2*x2 + b = 0, maka x2 = -(b + w1*x1) / w2
        x_vals = np.linspace(x_min, x_max, 100)
        y_vals = -(self.w_[0] + self.w_[1] * x_vals) / self.w_[2]
        plt.plot(x_vals, y_vals, 'b-', label=f'Decision boundary (Epoch {epoch+1})')

        plt.xlim(x_min, x_max)
        plt.ylim(y_min, y_max)
        plt.title(f"Decision Boundary Pada Epoch {epoch+1}")
        plt.xlabel('X1')
        plt.ylabel('X2')
        plt.legend()
        plt.show()

    # Fungsi utama Perceptron
    # Melakukan pelatihan model dengan algoritma Perceptron
    def fit(self, X, t):
        # Inisialisasi bobot dan bias awal = 0
        # Shape: [bias, bobot1, bobot2, ...]
        self.w_ = np.zeros(1 + X.shape[1])

        # Menyimpan hasil pada HasilPerceptron.txt
        with open("HasilPerceptron.txt", "w") as f:
            f.write("Masalah OR dengan Perceptron\n")
            f.write("----------------------------\n")
            f.write(f"Input :\n{X}\n")
            f.write(f"Target:\n{t}\n")
            f.write(f"Bobot awal : {self.w_[1:]}\n")
            f.write(f"Bias awal : {self.w_[0]}\n")
            f.write(f"Learning rate : {self.alpha}\n")
            f.write(f"Max Epoch : {self.epoch}\n")

            # Iterasi Perceptron(Epoch)
            # Setiap epoch adalah 1 kali proses pembelajaran dari semua data
            for epoch in range(self.epoch):
                f.write(f"\nEpoch {epoch + 1}/{self.epoch}\n")
                f.write("----------\n")
                error = np.array([])

                # Iterasi setiap pasang matriks input dengan targetnya
                # Proses pembelajaran untuk setiap data training
                for xi, target in zip(X, t):
                    # Periksa input dengan model Perceptron
                    # Menghasilkan prediksi: 1 atau -1
                    y_pred = self.predict(xi)

                    # Periksa apakah output sesuai target, jika iya maka error = 0
                    # Error = target - prediksi
                    error = np.append(error, target - y_pred)

                    # Modifikasi bobot dengan Delta Rule, jika error = 0 maka bobot tetap
                    # Delta Rule: Δw = α * error
                    # α (alpha) adalah learning rate yang mengontrol seberapa besar perubahan bobot
                    update = self.alpha * error[-1]

                    # Modifikasi bobot w
                    # Rumus: w_baru = w_lama + α * error * x
                    # Bobot diubah sebanding dengan input dan error
                    self.w_[1:] += update * xi

                    # Modifikasi bias b
                    # Rumus: b_baru = b_lama + α * error
                    # Bias diubah hanya sebanding dengan error
                    self.w_[0] += update

                    # Menuliskan hasil tiap iterasi input pada satu epoch
                    f.write(f"Input: {xi}, Target: {target}, Predict: {y_pred}, Error: {error[-1]}, Bobot: {self.w_[1:]}, Bias: {self.w_[0]}\n")

                # Simulasikan garis pemisah model Perceptron
                # Visualisasi untuk melihat perubahan decision boundary setiap epoch
                self.plot_decision_boundary(X, t, epoch)

                # Menuliskan penjumlahan kuadrat error setiap input
                # Sum Square Error (SSE) = Σ(error²)
                # SSE = 0 berarti semua prediksi benar (konvergen)
                f.write(f"Sum Square Error(SSE): {sum(error ** 2)}\n")

                # Periksa kondisi berhenti, jika penjumlahan kuadrat error setiap input = 0 atau max epoch tercapai
                if sum(error ** 2) == 0 or epoch + 1 == self.epoch:
                    f.write("--------------------------------------------------------------------------------\n")
                    f.write(f"Pelatihan berhenti pada epoch ke-{epoch + 1} karena ")
                    f.write("Sum Square Error(SSE) mencapai target.\n" 
                        if epoch + 1 != self.epoch else "max epoch tercapai.\n")

                # Menuliskan bobot terakhir
                # Bobot akhir adalah parameter yang telah dipelajari oleh model
                f.write(f"\nBobot akhir :{self.w_[1:]}\n")
                f.write(f"Bias akhir :{self.w_[0]}")
                
                # Keluar dari loop jika SSE sudah 0 (konvergen)
                if sum(error ** 2) == 0:
                    break
