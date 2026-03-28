# Import library
import numpy as np
import matplotlib.pyplot as plt
from sklearn.linear_model import LinearRegression

# Membuat data sembarang
penjualan = np.array([6, 5, 5, 4, 4, 3, 2, 2, 2, 1])
harga = np.array([16000, 18000, 27000, 34000, 50000, 68000, 65000, 81000, 85000, 90000])

# Menampilkan data
print("Data Penjualan :", penjualan)
print("Data Harga :", harga)

# Visualisasi scatter plot
plt.scatter(penjualan, harga)
plt.title("Grafik data penjualan dan harga")
plt.xlabel("Penjualan")
plt.ylabel("Harga")
plt.show()

# Membuat model regresi linear
X = penjualan.reshape(-1, 1)
y = harga

linreg = LinearRegression()
linreg.fit(X, y)

# Menampilkan persamaan regresi
print("Koefisien / slope :", linreg.coef_[0])
print("Intercept :", linreg.intercept_)

# Visualisasi hasil regresi
plt.scatter(X, y, color='red')
plt.plot(X, linreg.predict(X))
plt.title("Visualisasi model regresi data penjualan dan harga")
plt.xlabel("Penjualan")
plt.ylabel("Harga")
plt.show()