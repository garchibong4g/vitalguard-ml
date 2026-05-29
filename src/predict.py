#!/usr/bin/env python3
"""Inference module for VitalGuard"""

import pickle
import pandas as pd

class Predictor:
    def __init__(self, model_path):
        with open(model_path, 'rb') as f:
            self.model = pickle.load(f)
    
    def predict(self, X):
        """Predict on new data"""
        predictions = self.model.predict(X)
        probabilities = self.model.predict_proba(X)
        return predictions, probabilities
