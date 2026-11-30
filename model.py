"""
NumPy House Price Regression

Assembled from your step-by-step solutions.
"""

import numpy as np

# Step 1 - impute_nan_with_mean
def impute_nan_with_mean(X):
    """Replace every NaN in X with that column's nan-aware mean (all-NaN cols -> 0).

    Args:
        X: (N, F) array-like of floats, may contain NaN.

    Returns:
        (N, F) float ndarray with no NaNs.
    """
    X = X.T

    for i in range (len(X)):
        X_t = np.copy(X[i])
        len_t = len(X[i]) - np.sum(np.isnan(X_t))
        X_t[np.isnan(X_t)] = 0.0

        X[i] = np.array([np.sum(X_t) / len_t if np.isnan(scal) else scal for scal in X[i]]) 

    X[np.isnan(X)] = 0.0

    return X.T

# Step 2 - compute_iqr_bounds
def compute_iqr_bounds(X, k=1.5):
    q1 = np.percentile(X, 25, axis=0)
    q3 = np.percentile(X, 75, axis=0)

    iqr = q3 - q1
    lower = q1 - k * iqr
    upper = q3 + k * iqr
    
    return lower, upper

# Step 3 - clip_columns
def clip_columns(X, lower, upper):
    X = np.copy(X.T)

    for i in range(len(X)):
        X[i] = np.array([max(min(scal,upper[i]), lower[i]) for scal in X[i]])

    return X.T

# Step 4 - make_ratio_feature
def make_ratio_feature(numerator, denominator, eps=1e-8):
    out = np.array([num/(eps + den) for num, den in zip(numerator, denominator)])
    return out

# Step 5 - append_column
def append_column(X, col):
    out = np.copy(X.T)
    out = np.vstack((out,col))

    return out.T

# Step 6 - one_hot_encode
def one_hot_encode(labels):
    uni = np.unique(labels).tolist()
    out = np.zeros((len(labels), len(uni))) 
    
    labels = [uni.index(label) for label in labels]
    for i in range(len(out)):
        out[i][labels[i]] = 1
        
    return out

# Step 7 - fit_standardizer
def fit_standardizer(X):
    mean = np.mean(X, axis=0)
    std = np.std(X, axis=0)
    std = np.where(std == 0, 1.0, std)

    return mean, std

# Step 8 - apply_standardizer
def apply_standardizer(X, mean, std):
    return (X - mean) / std

# Step 9 - add_bias_column
def add_bias_column(X):
    ones = np.ones((X.shape[0], 1))
    return np.concatenate((ones, X), axis=1)

# Step 10 - make_shuffled_indices
def make_shuffled_indices(n_samples, seed):
    rng = np.random.default_rng(seed)
    return rng.permutation(n_samples)

# Step 11 - partition_indices
def partition_indices(indices, train_ratio, val_ratio):
    n = len(indices)
    train_end = int(n * train_ratio)
    val_end = int(n * val_ratio) + train_end

    train = indices[:train_end]
    val = indices[train_end:val_end]
    test = indices[val_end:]

    return train, val, test

# Step 12 - subset_xy
def subset_xy(X, y, indices):
    return X[indices], y[indices]

# Step 13 - ols_fit (not yet solved)
# TODO: implement

# Step 14 - ols_predict (not yet solved)
# TODO: implement

# Step 15 - mean_absolute_error (not yet solved)
# TODO: implement

# Step 16 - root_mean_squared_error (not yet solved)
# TODO: implement

# Step 17 - r_squared (not yet solved)
# TODO: implement

# Step 18 - residual_summary (not yet solved)
# TODO: implement

# Step 19 - prepare_cleaned_features (not yet solved)
# TODO: implement

# Step 20 - assemble_feature_matrix (not yet solved)
# TODO: implement

# Step 21 - make_train_val_test (not yet solved)
# TODO: implement

# Step 22 - standardize_and_add_bias (not yet solved)
# TODO: implement

# Step 23 - evaluate_predictions (not yet solved)
# TODO: implement

# Step 24 - house_price_pipeline (not yet solved)
# TODO: implement

