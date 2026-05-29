#!/usr/bin/env python3
"""Feature Engineering and Selection"""

from sklearn.feature_selection import SelectKBest, f_classif
import numpy as np

class FeatureEngineering:
    def __init__(self):
        self.selector = SelectKBest(f_classif, k=10)
    
    def select_features(self, X, y):
        X_selected = self.selector.fit_transform(X, y)
        return X_selected
    
    def get_feature_importance(self, X, y):
        self.selector.fit(X, y)
        scores = self.selector.scores_
        return dict(zip(X.columns, scores))
    
    def polynomial_features(self, X, degree=2):
        from sklearn.preprocessing import PolynomialFeatures
        poly = PolynomialFeatures(degree=degree)
        return poly.fit_transform(X)
