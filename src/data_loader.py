#!/usr/bin/env python3
"""Data Loading and Preprocessing"""

import pandas as pd
import numpy as np
from sklearn.preprocessing import StandardScaler

class DataLoader:
    def __init__(self, filepath):
        self.df = pd.read_csv(filepath)
        self.scaler = StandardScaler()
    
    def load_data(self):
        return self.df
    
    def handle_missing(self):
        self.df.fillna(self.df.mean(), inplace=True)
        return self.df
    
    def get_features_labels(self):
        X = self.df.drop('target', axis=1)
        y = self.df['target']
        return X, y
    
    def scale_features(self, X):
        return self.scaler.fit_transform(X)
