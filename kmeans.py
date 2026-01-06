import numpy as np
import matplotlib.pyplot as plt

# -----------------------------
# 1. Create Training Data
# -----------------------------
np.random.seed(42)

X_train = np.vstack((
    np.random.randn(100, 2) + [-6, 3],
    np.random.randn(100, 2) + [0, 9],
    np.random.randn(100, 2) + [5, -4]
))

# -----------------------------
# 2. Initialize Centroids
# -----------------------------
k = 3
centroids = X_train[np.random.choice(len(X_train), k, replace=False)]

# -----------------------------
# 3. K-Means Function
# -----------------------------
def k_means(X, centroids, iterations=100):
    for _ in range(iterations):

        # Distance from points to centroids
        distances = np.linalg.norm(X[:, None] - centroids, axis=2)

        # Assign nearest centroid
        labels = np.argmin(distances, axis=1)

        # Update centroids
        new_centroids = np.array([
            X[labels == i].mean(axis=0) for i in range(k)
        ])

        # Stop if centroids do not change
        if np.all(centroids == new_centroids):
            break

        centroids = new_centroids

    return labels, centroids

labels_train, centroids = k_means(X_train, centroids)

# -----------------------------
# 4. Unseen (Test) Data
# -----------------------------
X_test = np.array([
    [-5, 4],
    [1, 8],
    [6, -5],
    [-2, 10],
    [4, -3]
])

# Predict cluster for new points
dist_test = np.linalg.norm(X_test[:, None] - centroids, axis=2)
test_labels = np.argmin(dist_test, axis=1)

# Print result
for p, l in zip(X_test, test_labels):
    print(f"{p} → Cluster {l}")

# -----------------------------
# 5. Plot Result
# -----------------------------
plt.figure(figsize=(8, 6))

plt.scatter(X_train[:,0], X_train[:,1], c=labels_train, s=40)
plt.scatter(centroids[:,0], centroids[:,1], c='red', marker='^', s=200)
plt.scatter(X_test[:,0], X_test[:,1], c=test_labels, marker='X', s=150)

plt.title("Simple K-Means Clustering")
plt.xlabel("X")
plt.ylabel("Y")
plt.grid(True)
plt.show()