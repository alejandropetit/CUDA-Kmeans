import numpy as np
import csv

# Cantidad de puntos por cluster
n = 10000000

# Clusters 2D: centros
centers = np.array([
    [0, 0],
    [5, 5],
    [10, 0],
    [2,2],
    [1,7],
    [5,2],
    [4,9],
    [10,10],
    [0,8]
])

# Desviación estándar dentro del cluster
std = 0.5 

# Generar puntos
points = []
for cx, cy in centers:
    pts = np.random.normal(loc=[cx, cy], scale=std, size=(n, 2))
    points.extend(pts)

# Guardar CSV
with open("points_more.csv", "w", newline="") as f:
    writer = csv.writer(f)
    for x, y in points:
        writer.writerow([x, y])

print("points.csv generado con éxito.")
