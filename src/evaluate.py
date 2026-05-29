#!/usr/bin/env python3
"""Evaluation module for VitalGuard"""

import numpy as np
from sklearn.metrics import confusion_matrix, roc_curve, auc, f1_score

class Evaluator:
    @staticmethod
    def evaluate(y_true, y_pred, y_proba=None):
        """Calculate comprehensive metrics"""
        tn, fp, fn, tp = confusion_matrix(y_true, y_pred).ravel()
        
        accuracy = (tp + tn) / (tp + tn + fp + fn)
        precision = tp / (tp + fp) if (tp + fp) > 0 else 0
        recall = tp / (tp + fn) if (tp + fn) > 0 else 0
        f1 = f1_score(y_true, y_pred)
        
        auc_score = auc(*roc_curve(y_true, y_proba)[:2]) if y_proba is not None else 0
        
        return {
            'accuracy': accuracy,
            'precision': precision,
            'recall': recall,
            'f1': f1,
            'auc': auc_score,
            'confusion_matrix': (tn, fp, fn, tp)
        }
