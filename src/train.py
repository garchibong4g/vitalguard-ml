#!/usr/bin/env python3
"""VitalGuard - ML Training Pipeline for Cardiovascular Disease Prediction"""

import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split, cross_val_score
from sklearn.preprocessing import StandardScaler
from sklearn.ensemble import RandomForestClassifier
import xgboost as xgb
from sklearn.metrics import accuracy_score, precision_score, recall_score, roc_auc_score
import pickle
import json

class VitalGuardTrainer:
    def __init__(self, data_path="data/heart_disease.csv"):
        self.data = pd.read_csv(data_path)
        self.scaler = StandardScaler()
        self.models = {}
        
    def preprocess(self):
        """Data cleaning and preprocessing"""
        # Handle missing values
        self.data.fillna(self.data.mean(), inplace=True)
        
        # Separate features and target
        X = self.data.drop('target', axis=1)
        y = self.data['target']
        
        # Scale features
        X_scaled = self.scaler.fit_transform(X)
        
        return train_test_split(X_scaled, y, test_size=0.2, random_state=42, stratify=y)
    
    def train_xgboost(self, X_train, X_test, y_train, y_test):
        """Train XGBoost model"""
        print("[XGBoost] Training...")
        
        model = xgb.XGBClassifier(
            max_depth=7,
            learning_rate=0.1,
            n_estimators=200,
            subsample=0.8,
            random_state=42,
            eval_metric='logloss'
        )
        
        model.fit(X_train, y_train, 
                 eval_set=[(X_test, y_test)],
                 verbose=False)
        
        y_pred = model.predict(X_test)
        acc = accuracy_score(y_test, y_pred)
        auc = roc_auc_score(y_test, model.predict_proba(X_test)[:, 1])
        
        print(f"  Accuracy: {acc:.2%}, AUC: {auc:.4f}")
        self.models['xgboost'] = model
        return acc, auc
    
    def train_random_forest(self, X_train, X_test, y_train, y_test):
        """Train Random Forest model"""
        print("[Random Forest] Training...")
        
        model = RandomForestClassifier(
            n_estimators=100,
            max_depth=10,
            random_state=42
        )
        
        model.fit(X_train, y_train)
        
        y_pred = model.predict(X_test)
        acc = accuracy_score(y_test, y_pred)
        auc = roc_auc_score(y_test, model.predict_proba(X_test)[:, 1])
        
        print(f"  Accuracy: {acc:.2%}, AUC: {auc:.4f}")
        self.models['random_forest'] = model
        return acc, auc
    
    def cross_validate(self, X, y, model_name='xgboost'):
        """5-fold cross-validation"""
        print(f"[Cross-Validation] 5-fold CV for {model_name}...")
        
        if model_name == 'xgboost':
            model = self.models['xgboost']
        else:
            model = self.models['random_forest']
        
        scores = cross_val_score(model, X, y, cv=5, scoring='accuracy')
        print(f"  Fold scores: {[f'{s:.1%}' for s in scores]}")
        print(f"  Mean: {scores.mean():.1%} ± {scores.std():.1%}")
        
        return scores
    
    def save_model(self, model_name, path):
        """Save trained model"""
        with open(path, 'wb') as f:
            pickle.dump(self.models[model_name], f)
        print(f"  Saved to {path}")

def main():
    print("=" * 50)
    print("VitalGuard ML Training Pipeline")
    print("=" * 50)
    
    trainer = VitalGuardTrainer()
    
    # Preprocess data
    print("\n[Data Preprocessing]")
    X_train, X_test, y_train, y_test = trainer.preprocess()
    print(f"  Train: {X_train.shape[0]} samples, Test: {X_test.shape[0]} samples")
    
    # Train models
    print("\n[Model Training]")
    trainer.train_xgboost(X_train, X_test, y_train, y_test)
    trainer.train_random_forest(X_train, X_test, y_train, y_test)
    
    # Cross-validation
    print("\n[Validation]")
    trainer.cross_validate(X_train, y_train, 'xgboost')
    
    # Save models
    print("\n[Model Serialization]")
    trainer.save_model('xgboost', 'models/xgboost_best.pkl')
    trainer.save_model('random_forest', 'models/rf_best.pkl')
    
    print("\n✓ Training complete")

if __name__ == '__main__':
    main()
