#!/usr/bin/env python3
"""Feature Preprocessing and Engineering"""

from sklearn.preprocessing import StandardScaler, MinMaxScaler
import numpy as np

class Preprocessor:
    def __init__(self):
        self.scaler = StandardScaler()
    
    def standardize(self, X):
        return self.scaler.fit_transform(X)
    
    def normalize(self, X):
        return (X - X.min()) / (X.max() - X.min())
    
    def handle_outliers(self, X, threshold=3):
        Z = np.abs((X - X.mean()) / X.std())
        return X[np.all(Z < threshold, axis=1)]
    
    def impute_missing(self, X, strategy='mean'):
        if strategy == 'mean':
            return X.fillna(X.mean())
        elif strategy == 'median':
            return X.fillna(X.median())
