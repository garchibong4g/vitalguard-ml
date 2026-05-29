#!/usr/bin/env python3
"""Custom Metrics and Performance Monitoring"""

from sklearn.metrics import roc_auc_score, f1_score, confusion_matrix

class Metrics:
    @staticmethod
    def calculate_all(y_true, y_pred, y_proba):
        tn, fp, fn, tp = confusion_matrix(y_true, y_pred).ravel()
        
        accuracy = (tp + tn) / (tp + tn + fp + fn)
        precision = tp / (tp + fp)
        recall = tp / (tp + fn)
        f1 = f1_score(y_true, y_pred)
        auc = roc_auc_score(y_true, y_proba[:, 1])
        specificity = tn / (tn + fp)
        sensitivity = recall
        
        return {
            'accuracy': accuracy,
            'precision': precision,
            'recall': recall,
            'f1': f1,
            'auc': auc,
            'specificity': specificity,
            'sensitivity': sensitivity
        }
