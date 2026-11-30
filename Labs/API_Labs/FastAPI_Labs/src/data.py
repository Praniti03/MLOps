"""
Dataset: Breast Cancer Wisconsin (Diagnostic), built into scikit-learn.

The original lab used Iris (4 features, 3 classes). This version uses the
10 "mean" measurements of each tumour (binary task: malignant vs benign).
"""
from sklearn.datasets import load_breast_cancer
from sklearn.model_selection import train_test_split

# API field names, in the same order as the dataset's first 10 columns
FEATURE_NAMES = [
    "mean_radius", "mean_texture", "mean_perimeter", "mean_area", "mean_smoothness",
    "mean_compactness", "mean_concavity", "mean_concave_points", "mean_symmetry",
    "mean_fractal_dimension",
]
CLASS_NAMES = ["malignant", "benign"]  # target 0 = malignant, 1 = benign (scikit-learn's encoding)


def load_data():
    """Return X (569 x 10 mean features) and y (0 = malignant, 1 = benign)."""
    data = load_breast_cancer()
    X = data.data[:, :10]
    y = data.target
    return X, y


def split_data(X, y):
    """70/30 split with the original lab's seed; stratified because the classes are imbalanced."""
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.3, random_state=12, stratify=y)
    return X_train, X_test, y_train, y_test
