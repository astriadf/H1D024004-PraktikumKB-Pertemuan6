# Import library
import numpy as np
import matplotlib.pyplot as plt

# Buat kelas Backpropagation
class Backpropagation:
    # Simpan learning rate, epoch, dan target error dalam konstruktor serta inisialisasi bobot dan bias awal random
    def __init__(self, alpha, epoch, target_error):
        self.alpha = alpha      # Learning rate: kecepatan pembelajaran (0.3 = 30%)
        self.epoch = epoch      # Maksimum iterasi pelatihan
        self.target_error = target_error      # Target error untuk kondisi berhenti (contoh: 0.001)
        # Arsitektur jaringan: Input layer -> Hidden layer -> Output layer
        self.n_input = 2    # Jumlah neuron input (untuk XOR: x1 dan x2)
        self.n_hidden = 2   # Jumlah neuron hidden layer
        self.n_output = 1   # Jumlah neuron output (untuk XOR: 1 output)
        # Inisialisasi bobot dan bias secara random (0-1)
        # Bobot hidden: menghubungkan input ke hidden layer
        self.w_hidden = np.random.rand(self.n_input, self.n_hidden)
        # Bias hidden: threshold untuk aktivasi hidden layer
        self.b_hidden = np.random.rand(1, self.n_hidden)
        # Bobot output: menghubungkan hidden ke output layer
        self.w_output = np.random.rand(self.n_hidden, self.n_output)
        # Bias output: threshold untuk aktivasi output layer
        self.b_output = np.random.rand(1, self.n_output)

    # Fungsi menerapkan fungsi aktivasi sigmoid bipolar atau tanh
    # tanh menghasilkan output antara -1 sampai 1 (cocok untuk data bipolar)
    # Rumus: tanh(x) = (e^x - e^-x) / (e^x + e^-x)
    def bi_sigmoid(self, x):
        return np.tanh(x)

    # Fungsi menerapkan turunan fungsi aktivasi sigmoid bipolar atau tanh (asumsi x = output sigmoid bipolar/tanh)
    # Turunan tanh digunakan untuk backward propagation (menghitung gradient)
    # Rumus: d/dx tanh(x) = 1 - tanh²(x)
    # Digunakan untuk menghitung seberapa besar perubahan bobot yang diperlukan
    def deriv_bi_sigmoid(self, x):
        return 1 - x**2

    # Fungsi membuat simulasi perbaikan bobot dan bias
    # Visualisasi grafik penurunan error setiap epoch
    # Grafik ini menunjukkan proses pembelajaran: error menurun = model belajar
    def plot_error(self, x, epoch):
        plt.plot(range(1, epoch + 1), x, linestyle='-', color='b', label='Error')

        # Menandai error terakhir pada grafik
        final_error = x[-1]
        plt.annotate(f'Epoch {epoch}, Error: {final_error:.4f}',
            xy=(epoch, final_error),
            xytext=(epoch - len(x) * 0.2, final_error + 0.05),
            arrowprops=dict(facecolor='black', arrowstyle="->"),
            fontsize=10, color='red')
        
        plt.title('Perbaikan Error Setiap Epoch')
        plt.xlabel('Epoch')
        plt.ylabel('Sum Square Error(SSE)')
        plt.grid(True)
        plt.legend()
        plt.show()

    # Fungsi utama Backpropagation
    # Algoritma: Forward Propagation -> Hitung Error -> Backward Propagation -> Update Bobot
    def fit(self, X, t):
        errors_per_epoch = []   # Menyimpan error setiap epoch untuk visualisasi

        # Menyimpan hasil pada hasilBackpropagation.txt
        with open("hasilBackpropagation.txt", "w") as f:
            f.write("Masalah XOR dengan Backpropagation\n")
            f.write("-----------------------------------\n")
            f.write(f"Input :\n{X}\n")
            f.write(f"Target :\n{t}\n\n")
            f.write(f"Bobot awal hidden layer :\n{self.w_hidden}\n\n")
            f.write(f"Bias awal hidden layer :\n{self.b_hidden}\n\n")
            f.write(f"Bobot awal output layer :\n{self.w_output}\n\n")
            f.write(f"Bias awal output layer :\n{self.b_output}\n\n")
            f.write(f"Learning rate : {self.alpha}\n")
            f.write(f"Max Epoch : {self.epoch}\n\n")
            
            # Iterasi Backpropagation(epoch)
            # Setiap epoch = 1 kali pembelajaran dari semua data training
            for epoch in range(self.epoch):
                f.write("---------------------------------------------\n")
                f.write(f"Epoch {epoch + 1}/{self.epoch}\n")
                f.write("------------\n")
                total_error = 0     # Akumulasi error untuk menghitung SSE
                count = 1           # Counter untuk nomor data
                output = np.array([])   # Menyimpan semua output prediksi

                # Iterasi setiap pasang matriks input dengan targetnya
                # Proses pembelajaran untuk setiap data training
                for xi, target in zip(X, t):
                    f.write(f"Data ke-{count}\n")
                    f.write("----------\n")

                    # ========== FORWARD PROPAGATION ==========
                    f.write("------------ Forward Propagation------------\n")
                    # Fase 1: Input ke Hidden Layer
                    # Operasikan input dengan hidden layer
                    # Rumus: h_in = b_hidden + Σ(x_i * w_hidden_i)
                    h_in = np.dot(xi, self.w_hidden) + self.b_hidden
                    f.write(f"Operasi input ke hidden layer:\n{h_in}\n\n")
                    
                    # Aktivasi hasil operasi hidden layer dengan fungsi tanh
                    # Fungsi tanh mengubah h_in menjadi nilai antara -1 dan 1
                    h = self.bi_sigmoid(h_in)
                    f.write(f"Aktivasi hidden layer:\n{h}\n\n")

                    # Fase 2: Hidden ke Output Layer
                    # Operasikan hidden layer dengan output layer
                    # Rumus: y_in = b_output + Σ(h_i * w_output_i)
                    y_in = np.dot(h, self.w_output) + self.b_output
                    f.write(f"Operasi hidden ke output layer:\n{y_in}\n\n")
                    
                    # Aktivasi hasil operasi output layer dengan fungsi tanh
                    # Hasil akhir prediksi model
                    y = self.bi_sigmoid(y_in)
                    output = np.append(output, y)
                    f.write(f"Aktivasi output layer:\n{y}\n")

                    # ========== BACKWARD PROPAGATION ==========
                    f.write("------------ Backward Propagation------------\n")
                    # Fase 3: Hitung Error dan Propagasi Mundur
                    # Hitung error output layer terhadap target
                    # Error = target - prediksi
                    # Error positif: prediksi terlalu kecil
                    # Error negatif: prediksi terlalu besar
                    error = target - y
                    total_error += np.sum(error**2)     # Akumulasi error kuadrat untuk SSE
                    f.write(f"Error:\n{error}\n\n")
                    
                    # Operasikan error dengan turunan dari aktivasi output layer
                    # Delta output (d_y) = error * turunan_tanh(y)
                    # Delta ini menunjukkan seberapa besar output perlu diubah
                    d_y = error * self.deriv_bi_sigmoid(y)
                    f.write(f"Delta output (d_y):\n{d_y}\n\n")

                    # Hitung error hidden layer
                    # Error dipropagasi mundur dari output ke hidden layer
                    # Rumus: error_h = Σ(delta_output * w_output^T)
                    error_h = np.dot(d_y, self.w_output.T)
                    f.write(f"Error hidden layer (error_h):\n{error_h}\n\n")
                    
                    # Operasikan error dengan turunan dari aktivasi hidden layer
                    # Delta hidden (d_h) = error_h * turunan_tanh(h)
                    # Delta ini menunjukkan seberapa besar hidden layer perlu diubah
                    d_h = error_h * self.deriv_bi_sigmoid(h)
                    f.write(f"Delta hidden layer (d_h):\n{d_h}\n\n")

                    # ========== UPDATE BOBOT DAN BIAS ==========
                    # Fase 4: Perbaiki Bobot Output Layer
                    # Rumus: w_output_baru = w_output_lama + α * (h^T * delta_output)
                    # Bobot diubah sebanding dengan aktivasi hidden dan delta output                    self.w_output += np.dot(h.T, d_y) * self.alpha
                    self.w_output += np.dot(h.T, d_y) * self.alpha
                    f.write(f"Bobot output layer baru (w_output):\n{self.w_output}\n\n")

                    # Rumus: b_output_baru = b_output_lama + α * delta_output
                    # Bias diubah sebanding dengan delta output
                    self.b_output += np.sum(d_y, axis=0, keepdims=True) * self.alpha
                    f.write(f"Bias output layer baru (b_output):\n{self.b_output}\n\n")

                    # Fase 5: Perbaiki Bobot Hidden Layer
                    # Rumus: w_hidden_baru = w_hidden_lama + α * (x^T * delta_hidden)
                    # Bobot diubah sebanding dengan input dan delta hidden
                    self.w_hidden += np.dot(xi.reshape(2,1), d_h) * self.alpha
                    f.write(f"Bobot hidden layer baru (w_hidden):\n{self.w_hidden}\n\n")
                    
                    # Rumus: b_hidden_baru = b_hidden_lama + α * delta_hidden
                    # Bias diubah sebanding dengan delta hidden
                    self.b_hidden += np.sum(d_h, axis=0, keepdims=True) * self.alpha
                    f.write(f"Bias hidden layer baru (b_hidden):\n{self.b_hidden}\n")

                    f.write("---------------------------------------------\n")
                    count += 1
                    
                # Hitung Sum Square Error (SSE) pada setiap epoch
                # SSE = rata-rata dari jumlah kuadrat error semua data
                # SSE kecil = prediksi mendekati target = model bagus
                average_error = total_error / len(X)
                errors_per_epoch.append(average_error)
                f.write(f"Output : {output.reshape(1,4)}\n")
                f.write(f"Sum Square Error(SSE) epoch ke-{epoch + 1}: {average_error}\n")
            
                # Cek kondisi berhenti, jika Sum Square Error(SSE) kurang dari target error atau max epoch tercapai
                if average_error < self.target_error or epoch + 1 == self.epoch:
                    f.write("----------------------------------------------------------------------------------\n")
                    f.write(f"Pelatihan berhenti pada epoch ke-{epoch + 1} karena ")
                    f.write("Sum Square Error(SSE) mencapai target.\n" if epoch + 1 != self.epoch else "max epoch tercapai.\n")
                    f.write(f"Bobot akhir hidden layer:\n{self.w_hidden}\n\n")
                    f.write(f"Bias akhir hidden layer:\n{self.b_hidden}\n\n")
                    f.write(f"Bobot akhir output layer:\n{self.w_output}\n\n")
                    f.write(f"Bias akhir output layer :\n{self.b_output}")

                    # Tampilkan grafik penurunan error
                    self.plot_error(errors_per_epoch, epoch + 1)
                    break


