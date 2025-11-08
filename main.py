import math
from collections import Counter

dataset = [
    ((1, 1), "A"),
    ((0, 1), "A"),
    ((1, 2), "A"),
    ((2, 1), "A"),
    ((9, 8), "B"),
    ((8, 9), "B"),
    ((9, 9), "B"),
    ((8, 8), "B"),
]

point = (6, 7)


def euclidean_distance(p1, p2):
    # Compute Euclidean distance between two points
    return math.sqrt(sum((x - y) ** 2 for x, y in zip(p1, p2)))


def knn_predict(data, query_point, k=3):
    # Compute distances from query_point to all points in data
    distances = [(euclidean_distance(query_point, point), label) for point, label in data]

    # Sort by distance
    distances.sort(key=lambda x: x[0])

    # Pick the labels of the k nearest neighbors
    k_labels = [label for _, label in distances[:k]]

    # Return the most common label
    return Counter(k_labels).most_common(1)[0][0]


if __name__ == '__main__':
    area_of = knn_predict(dataset, point)
    print(f"The point is in the area of '{area_of}'")
