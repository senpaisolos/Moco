"""
Hyperparameter Tuning for MoCo Medical Image Classification

This script performs systematic hyperparameter tuning experiments:
1. Queue size (K)
2. Momentum coefficient (m)
3. Temperature (T)
4. Learning rate
5. Projection dimension

Author: GROUP 12
Date: Fall 2023
"""

import torch
import torch.nn as nn
import torch.optim as optim
import torchvision.models as models
from torch.utils.data import DataLoader
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from tqdm import tqdm
import json
import os
from itertools import product

# Import MoCo model and utilities
# (Assumes moco_model.py contains MoCo class)
from moco_model import MoCo, LinearClassifier, train_moco, train_linear_classifier, evaluate_classifier


class HyperparameterTuner:
    """
    Systematic hyperparameter tuning for MoCo
    """
    def __init__(self, unlabeled_loader, train_loader, val_loader, test_loader, 
                 device='cuda', results_dir='./tuning_results'):
        self.unlabeled_loader = unlabeled_loader
        self.train_loader = train_loader
        self.val_loader = val_loader
        self.test_loader = test_loader
        self.device = device
        self.results_dir = results_dir
        
        os.makedirs(results_dir, exist_ok=True)
        
        self.results = []
    
    def tune_queue_size(self, K_values=[1024, 2048, 4096, 8192], 
                       pretrain_epochs=50, finetune_epochs=50):
        """
        Tune queue size parameter K
        """
        print("\n" + "="*60)
        print("EXPERIMENT 1: QUEUE SIZE TUNING")
        print("="*60)
        
        results = {}
        
        for K in K_values:
            print(f"\n--- Training with Queue Size K={K} ---")
            
            try:
                # Initialize MoCo model
                model = MoCo(
                    base_encoder=models.resnet18,
                    dim=128,
                    K=K,
                    m=0.999,
                    T=0.07
                )
                
                # Pre-train
                model, history = train_moco(
                    model, 
                    self.unlabeled_loader,
                    epochs=pretrain_epochs,
                    device=self.device,
                    lr=0.03
                )
                
                # Extract encoder
                encoder = model.get_encoder().to(self.device)
                
                # Fine-tune
                classifier, ft_history = train_linear_classifier(
                    encoder,
                    self.train_loader,
                    self.val_loader,
                    epochs=finetune_epochs,
                    device=self.device
                )
                
                # Evaluate
                metrics = evaluate_classifier(classifier, self.test_loader, device=self.device)
                
                results[K] = {
                    'accuracy': metrics['accuracy'],
                    'auc_roc': metrics['auc_roc'],
                    'f1_score': metrics['f1_score'],
                    'final_pretrain_loss': history['loss'][-1],
                    'best_val_acc': max(ft_history['val_acc'])
                }
                
                self.results.append({
                    'experiment': 'queue_size',
                    'K': K,
                    'm': 0.999,
                    'T': 0.07,
                    'dim': 128,
                    **results[K]
                })
                
                print(f"\nResults for K={K}:")
                print(f"  Test Accuracy: {metrics['accuracy']*100:.2f}%")
                print(f"  AUC-ROC: {metrics['auc_roc']:.4f}")
                print(f"  F1-Score: {metrics['f1_score']:.4f}")
                
            except Exception as e:
                print(f"Error with K={K}: {str(e)}")
                results[K] = None
        
        self._save_results('queue_size_results.json', results)
        self._plot_queue_size_results(results)
        
        return results
    
    def tune_momentum(self, m_values=[0.9, 0.99, 0.995, 0.999], 
                     pretrain_epochs=50, finetune_epochs=50):
        """
        Tune momentum coefficient parameter m
        """
        print("\n" + "="*60)
        print("EXPERIMENT 2: MOMENTUM COEFFICIENT TUNING")
        print("="*60)
        
        results = {}
        
        for m in m_values:
            print(f"\n--- Training with Momentum m={m} ---")
            
            try:
                model = MoCo(
                    base_encoder=models.resnet18,
                    dim=128,
                    K=4096,
                    m=m,
                    T=0.07
                )
                
                model, history = train_moco(
                    model,
                    self.unlabeled_loader,
                    epochs=pretrain_epochs,
                    device=self.device,
                    lr=0.03
                )
                
                encoder = model.get_encoder().to(self.device)
                
                classifier, ft_history = train_linear_classifier(
                    encoder,
                    self.train_loader,
                    self.val_loader,
                    epochs=finetune_epochs,
                    device=self.device
                )
                
                metrics = evaluate_classifier(classifier, self.test_loader, device=self.device)
                
                results[m] = {
                    'accuracy': metrics['accuracy'],
                    'auc_roc': metrics['auc_roc'],
                    'f1_score': metrics['f1_score'],
                    'final_pretrain_loss': history['loss'][-1],
                    'best_val_acc': max(ft_history['val_acc'])
                }
                
                self.results.append({
                    'experiment': 'momentum',
                    'K': 4096,
                    'm': m,
                    'T': 0.07,
                    'dim': 128,
                    **results[m]
                })
                
                print(f"\nResults for m={m}:")
                print(f"  Test Accuracy: {metrics['accuracy']*100:.2f}%")
                print(f"  AUC-ROC: {metrics['auc_roc']:.4f}")
                
            except Exception as e:
                print(f"Error with m={m}: {str(e)}")
                results[m] = None
        
        self._save_results('momentum_results.json', results)
        self._plot_momentum_results(results)
        
        return results
    
    def tune_temperature(self, T_values=[0.03, 0.05, 0.07, 0.1, 0.2], 
                        pretrain_epochs=50, finetune_epochs=50):
        """
        Tune temperature parameter T
        """
        print("\n" + "="*60)
        print("EXPERIMENT 3: TEMPERATURE TUNING")
        print("="*60)
        
        results = {}
        
        for T in T_values:
            print(f"\n--- Training with Temperature T={T} ---")
            
            try:
                model = MoCo(
                    base_encoder=models.resnet18,
                    dim=128,
                    K=4096,
                    m=0.999,
                    T=T
                )
                
                model, history = train_moco(
                    model,
                    self.unlabeled_loader,
                    epochs=pretrain_epochs,
                    device=self.device,
                    lr=0.03
                )
                
                encoder = model.get_encoder().to(self.device)
                
                classifier, ft_history = train_linear_classifier(
                    encoder,
                    self.train_loader,
                    self.val_loader,
                    epochs=finetune_epochs,
                    device=self.device
                )
                
                metrics = evaluate_classifier(classifier, self.test_loader, device=self.device)
                
                results[T] = {
                    'accuracy': metrics['accuracy'],
                    'auc_roc': metrics['auc_roc'],
                    'f1_score': metrics['f1_score'],
                    'final_pretrain_loss': history['loss'][-1],
                    'best_val_acc': max(ft_history['val_acc'])
                }
                
                self.results.append({
                    'experiment': 'temperature',
                    'K': 4096,
                    'm': 0.999,
                    'T': T,
                    'dim': 128,
                    **results[T]
                })
                
                print(f"\nResults for T={T}:")
                print(f"  Test Accuracy: {metrics['accuracy']*100:.2f}%")
                print(f"  AUC-ROC: {metrics['auc_roc']:.4f}")
                
            except Exception as e:
                print(f"Error with T={T}: {str(e)}")
                results[T] = None
        
        self._save_results('temperature_results.json', results)
        self._plot_temperature_results(results)
        
        return results
    
    def tune_projection_dim(self, dim_values=[64, 128, 256, 512], 
                           pretrain_epochs=50, finetune_epochs=50):
        """
        Tune projection dimension parameter
        """
        print("\n" + "="*60)
        print("EXPERIMENT 4: PROJECTION DIMENSION TUNING")
        print("="*60)
        
        results = {}
        
        for dim in dim_values:
            print(f"\n--- Training with Projection Dim={dim} ---")
            
            try:
                model = MoCo(
                    base_encoder=models.resnet18,
                    dim=dim,
                    K=4096,
                    m=0.999,
                    T=0.07
                )
                
                model, history = train_moco(
                    model,
                    self.unlabeled_loader,
                    epochs=pretrain_epochs,
                    device=self.device,
                    lr=0.03
                )
                
                encoder = model.get_encoder().to(self.device)
                
                classifier, ft_history = train_linear_classifier(
                    encoder,
                    self.train_loader,
                    self.val_loader,
                    epochs=finetune_epochs,
                    device=self.device
                )
                
                metrics = evaluate_classifier(classifier, self.test_loader, device=self.device)
                
                results[dim] = {
                    'accuracy': metrics['accuracy'],
                    'auc_roc': metrics['auc_roc'],
                    'f1_score': metrics['f1_score'],
                    'final_pretrain_loss': history['loss'][-1],
                    'best_val_acc': max(ft_history['val_acc'])
                }
                
                self.results.append({
                    'experiment': 'projection_dim',
                    'K': 4096,
                    'm': 0.999,
                    'T': 0.07,
                    'dim': dim,
                    **results[dim]
                })
                
                print(f"\nResults for dim={dim}:")
                print(f"  Test Accuracy: {metrics['accuracy']*100:.2f}%")
                print(f"  AUC-ROC: {metrics['auc_roc']:.4f}")
                
            except Exception as e:
                print(f"Error with dim={dim}: {str(e)}")
                results[dim] = None
        
        self._save_results('projection_dim_results.json', results)
        self._plot_projection_dim_results(results)
        
        return results
    
    def tune_learning_rate(self, lr_values=[0.001, 0.01, 0.03, 0.1], 
                          pretrain_epochs=50, finetune_epochs=50):
        """
        Tune learning rate parameter
        """
        print("\n" + "="*60)
        print("EXPERIMENT 5: LEARNING RATE TUNING")
        print("="*60)
        
        results = {}
        
        for lr in lr_values:
            print(f"\n--- Training with Learning Rate lr={lr} ---")
            
            try:
                model = MoCo(
                    base_encoder=models.resnet18,
                    dim=128,
                    K=4096,
                    m=0.999,
                    T=0.07
                )
                
                model, history = train_moco(
                    model,
                    self.unlabeled_loader,
                    epochs=pretrain_epochs,
                    device=self.device,
                    lr=lr
                )
                
                encoder = model.get_encoder().to(self.device)
                
                classifier, ft_history = train_linear_classifier(
                    encoder,
                    self.train_loader,
                    self.val_loader,
                    epochs=finetune_epochs,
                    device=self.device
                )
                
                metrics = evaluate_classifier(classifier, self.test_loader, device=self.device)
                
                results[lr] = {
                    'accuracy': metrics['accuracy'],
                    'auc_roc': metrics['auc_roc'],
                    'f1_score': metrics['f1_score'],
                    'final_pretrain_loss': history['loss'][-1],
                    'best_val_acc': max(ft_history['val_acc'])
                }
                
                self.results.append({
                    'experiment': 'learning_rate',
                    'K': 4096,
                    'm': 0.999,
                    'T': 0.07,
                    'dim': 128,
                    'lr': lr,
                    **results[lr]
                })
                
                print(f"\nResults for lr={lr}:")
                print(f"  Test Accuracy: {metrics['accuracy']*100:.2f}%")
                print(f"  AUC-ROC: {metrics['auc_roc']:.4f}")
                
            except Exception as e:
                print(f"Error with lr={lr}: {str(e)}")
                results[lr] = None
        
        self._save_results('learning_rate_results.json', results)
        self._plot_learning_rate_results(results)
        
        return results
    
    def grid_search(self, param_grid, pretrain_epochs=50, finetune_epochs=50, top_k=5):
        """
        Perform grid search over multiple hyperparameters
        
        Args:
            param_grid: Dictionary with parameter names as keys and lists of values
                       Example: {'K': [2048, 4096], 'm': [0.99, 0.999], 'T': [0.05, 0.07]}
        """
        print("\n" + "="*60)
        print("GRID SEARCH OPTIMIZATION")
        print("="*60)
        
        # Generate all combinations
        param_names = list(param_grid.keys())
        param_values = list(param_grid.values())
        combinations = list(product(*param_values))
        
        print(f"\nTotal combinations to try: {len(combinations)}")
        print(f"Parameters: {param_names}\n")
        
        results = []
        
        for i, combo in enumerate(combinations):
            params = dict(zip(param_names, combo))
            print(f"\n--- Combination {i+1}/{len(combinations)} ---")
            print(f"Parameters: {params}")
            
            try:
                # Set default values for missing parameters
                K = params.get('K', 4096)
                m = params.get('m', 0.999)
                T = params.get('T', 0.07)
                dim = params.get('dim', 128)
                lr = params.get('lr', 0.03)
                
                model = MoCo(
                    base_encoder=models.resnet18,
                    dim=dim,
                    K=K,
                    m=m,
                    T=T
                )
                
                model, history = train_moco(
                    model,
                    self.unlabeled_loader,
                    epochs=pretrain_epochs,
                    device=self.device,
                    lr=lr
                )
                
                encoder = model.get_encoder().to(self.device)
                
                classifier, ft_history = train_linear_classifier(
                    encoder,
                    self.train_loader,
                    self.val_loader,
                    epochs=finetune_epochs,
                    device=self.device
                )
                
                metrics = evaluate_classifier(classifier, self.test_loader, device=self.device)
                
                result = {
                    **params,
                    'accuracy': metrics['accuracy'],
                    'auc_roc': metrics['auc_roc'],
                    'f1_score': metrics['f1_score'],
                    'final_pretrain_loss': history['loss'][-1],
                    'best_val_acc': max(ft_history['val_acc'])
                }
                
                results.append(result)
                
                print(f"\nResults:")
                print(f"  Test Accuracy: {metrics['accuracy']*100:.2f}%")
                print(f"  AUC-ROC: {metrics['auc_roc']:.4f}")
                
            except Exception as e:
                print(f"Error with combination {params}: {str(e)}")
        
        # Sort by accuracy
        results_sorted = sorted(results, key=lambda x: x['accuracy'], reverse=True)
        
        print("\n" + "="*60)
        print(f"TOP {top_k} CONFIGURATIONS")
        print("="*60)
        
        for i, result in enumerate(results_sorted[:top_k], 1):
            print(f"\n{i}. Configuration:")
            for key, value in result.items():
                if key in param_names:
                    print(f"   {key}: {value}")
            print(f"   Accuracy: {result['accuracy']*100:.2f}%")
            print(f"   AUC-ROC: {result['auc_roc']:.4f}")
            print(f"   F1-Score: {result['f1_score']:.4f}")
        
        # Save results
        self._save_results('grid_search_results.json', results_sorted)
        
        # Create visualization
        self._plot_grid_search_results(results_sorted, param_names)
        
        return results_sorted
    
    def _save_results(self, filename, results):
        """Save results to JSON file"""
        filepath = os.path.join(self.results_dir, filename)
        
        # Convert numpy types to Python types for JSON serialization
        def convert_types(obj):
            if isinstance(obj, dict):
                return {k: convert_types(v) for k, v in obj.items()}
            elif isinstance(obj, (np.int64, np.int32)):
                return int(obj)
            elif isinstance(obj, (np.float64, np.float32)):
                return float(obj)
            elif isinstance(obj, np.ndarray):
                return obj.tolist()
            return obj
        
        results_converted = convert_types(results)
        
        with open(filepath, 'w') as f:
            json.dump(results_converted, f, indent=2)
        
        print(f"\nResults saved to: {filepath}")
    
    def _plot_queue_size_results(self, results):
        """Visualize queue size tuning results"""
        valid_results = {k: v for k, v in results.items() if v is not None}
        
        if not valid_results:
            return
        
        K_values = list(valid_results.keys())
        accuracies = [v['accuracy']*100 for v in valid_results.values()]
        auc_rocs = [v['auc_roc'] for v in valid_results.values()]
        
        fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 5))
        
        ax1.plot(K_values, accuracies, marker='o', linewidth=2, markersize=8)
        ax1.set_xlabel('Queue Size (K)', fontsize=12)
        ax1.set_ylabel('Test Accuracy (%)', fontsize=12)
        ax1.set_title('Accuracy vs Queue Size', fontsize=14)
        ax1.grid(True, alpha=0.3)
        
        ax2.plot(K_values, auc_rocs, marker='s', linewidth=2, markersize=8, color='orange')
        ax2.set_xlabel('Queue Size (K)', fontsize=12)
        ax2.set_ylabel('AUC-ROC', fontsize=12)
        ax2.set_title('AUC-ROC vs Queue Size', fontsize=14)
        ax2.grid(True, alpha=0.3)
        
        plt.tight_layout()
        plt.savefig(os.path.join(self.results_dir, 'queue_size_tuning.png'), dpi=300)
        plt.show()
    
    def _plot_momentum_results(self, results):
        """Visualize momentum tuning results"""
        valid_results = {k: v for k, v in results.items() if v is not None}
        
        if not valid_results:
            return
        
        m_values = list(valid_results.keys())
        accuracies = [v['accuracy']*100 for v in valid_results.values()]
        auc_rocs = [v['auc_roc'] for v in valid_results.values()]
        
        fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 5))
        
        ax1.plot(m_values, accuracies, marker='o', linewidth=2, markersize=8)
        ax1.set_xlabel('Momentum Coefficient (m)', fontsize=12)
        ax1.set_ylabel('Test Accuracy (%)', fontsize=12)
        ax1.set_title('Accuracy vs Momentum', fontsize=14)
        ax1.grid(True, alpha=0.3)
        
        ax2.plot(m_values, auc_rocs, marker='s', linewidth=2, markersize=8, color='orange')
        ax2.set_xlabel('Momentum Coefficient (m)', fontsize=12)
        ax2.set_ylabel('AUC-ROC', fontsize=12)
        ax2.set_title('AUC-ROC vs Momentum', fontsize=14)
        ax2.grid(True, alpha=0.3)
        
        plt.tight_layout()
        plt.savefig(os.path.join(self.results_dir, 'momentum_tuning.png'), dpi=300)
        plt.show()
    
    def _plot_temperature_results(self, results):
        """Visualize temperature tuning results"""
        valid_results = {k: v for k, v in results.items() if v is not None}
        
        if not valid_results:
            return
        
        T_values = list(valid_results.keys())
        accuracies = [v['accuracy']*100 for v in valid_results.values()]
        auc_rocs = [v['auc_roc'] for v in valid_results.values()]
        
        fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 5))
        
        ax1.plot(T_values, accuracies, marker='o', linewidth=2, markersize=8)
        ax1.set_xlabel('Temperature (T)', fontsize=12)
        ax1.set_ylabel('Test Accuracy (%)', fontsize=12)
        ax1.set_title('Accuracy vs Temperature', fontsize=14)
        ax1.grid(True, alpha=0.3)
        
        ax2.plot(T_values, auc_rocs, marker='s', linewidth=2, markersize=8, color='orange')
        ax2.set_xlabel('Temperature (T)', fontsize=12)
        ax2.set_ylabel('AUC-ROC', fontsize=12)
        ax2.set_title('AUC-ROC vs Temperature', fontsize=14)
        ax2.grid(True, alpha=0.3)
        
        plt.tight_layout()
        plt.savefig(os.path.join(self.results_dir, 'temperature_tuning.png'), dpi=300)
        plt.show()
    
    def _plot_projection_dim_results(self, results):
        """Visualize projection dimension tuning results"""
        valid_results = {k: v for k, v in results.items() if v is not None}
        
        if not valid_results:
            return
        
        dim_values = list(valid_results.keys())
        accuracies = [v['accuracy']*100 for v in valid_results.values()]
        auc_rocs = [v['auc_roc'] for v in valid_results.values()]
        
        fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 5))
        
        ax1.plot(dim_values, accuracies, marker='o', linewidth=2, markersize=8)
        ax1.set_xlabel('Projection Dimension', fontsize=12)
        ax1.set_ylabel('Test Accuracy (%)', fontsize=12)
        ax1.set_title('Accuracy vs Projection Dimension', fontsize=14)
        ax1.grid(True, alpha=0.3)
        
        ax2.plot(dim_values, auc_rocs, marker='s', linewidth=2, markersize=8, color='orange')
        ax2.set_xlabel('Projection Dimension', fontsize=12)
        ax2.set_ylabel('AUC-ROC', fontsize=12)
        ax2.set_title('AUC-ROC vs Projection Dimension', fontsize=14)
        ax2.grid(True, alpha=0.3)
        
        plt.tight_layout()
        plt.savefig(os.path.join(self.results_dir, 'projection_dim_tuning.png'), dpi=300)
        plt.show()
    
    def _plot_learning_rate_results(self, results):
        """Visualize learning rate tuning results"""
        valid_results = {k: v for k, v in results.items() if v is not None}
        
        if not valid_results:
            return
        
        lr_values = list(valid_results.keys())
        accuracies = [v['accuracy']*100 for v in valid_results.values()]
        auc_rocs = [v['auc_roc'] for v in valid_results.values()]
        
        fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 5))
        
        ax1.semilogx(lr_values, accuracies, marker='o', linewidth=2, markersize=8)
        ax1.set_xlabel('Learning Rate', fontsize=12)
        ax1.set_ylabel('Test Accuracy (%)', fontsize=12)
        ax1.set_title('Accuracy vs Learning Rate', fontsize=14)
        ax1.grid(True, alpha=0.3)
        
        ax2.semilogx(lr_values, auc_rocs, marker='s', linewidth=2, markersize=8, color='orange')
        ax2.set_xlabel('Learning Rate', fontsize=12)
        ax2.set_ylabel('AUC-ROC', fontsize=12)
        ax2.set_title('AUC-ROC vs Learning Rate', fontsize=14)
        ax2.grid(True, alpha=0.3)
        
        plt.tight_layout()
        plt.savefig(os.path.join(self.results_dir, 'learning_rate_tuning.png'), dpi=300)
        plt.show()
    
    def _plot_grid_search_results(self, results, param_names):
        """Visualize grid search results"""
        df = pd.DataFrame(results)
        
        # Plot 1: Top configurations
        top_10 = df.head(10)
        
        fig, ax = plt.subplots(figsize=(12, 6))
        x = range(len(top_10))
        ax.bar(x, top_10['accuracy']*100, color='steelblue', alpha=0.7, label='Accuracy')
        ax2 = ax.twinx()
        ax2.plot(x, top_10['auc_roc'], 'ro-', label='AUC-ROC')
        
        ax.set_xlabel('Configuration Rank', fontsize=12)
        ax.set_ylabel('Accuracy (%)', fontsize=12)
        ax2.set_ylabel('AUC-ROC', fontsize=12)
        ax.set_title('Top 10 Configurations', fontsize=14)
        ax.legend(loc='upper left')
        ax2.legend(loc='upper right')
        ax.grid(True, alpha=0.3)
        
        plt.tight_layout()
        plt.savefig(os.path.join(self.results_dir, 'grid_search_top10.png'), dpi=300)
        plt.show()
        
        # Plot 2: Parameter importance (if we have enough data)
        if len(results) > 10:
            fig, axes = plt.subplots(1, len(param_names), figsize=(5*len(param_names), 5))
            
            if len(param_names) == 1:
                axes = [axes]
            
            for ax, param in zip(axes, param_names):
                param_groups = df.groupby(param)['accuracy'].mean().sort_values(ascending=False)
                
                ax.bar(range(len(param_groups)), param_groups.values*100)
                ax.set_xticks(range(len(param_groups)))
                ax.set_xticklabels([str(x) for x in param_groups.index], rotation=45)
                ax.set_xlabel(param, fontsize=12)
                ax.set_ylabel('Average Accuracy (%)', fontsize=12)
                ax.set_title(f'Effect of {param}', fontsize=14)
                ax.grid(True, alpha=0.3, axis='y')
            
            plt.tight_layout()
            plt.savefig(os.path.join(self.results_dir, 'grid_search_param_effects.png'), dpi=300)
            plt.show()
    
    def export_summary(self):
        """Export comprehensive summary of all tuning experiments"""
        df = pd.DataFrame(self.results)
        
        summary_path = os.path.join(self.results_dir, 'tuning_summary.csv')
        df.to_csv(summary_path, index=False)
        
        print(f"\nFull tuning summary exported to: {summary_path}")
        
        # Print best configuration for each experiment
        print("\n" + "="*60)
        print("BEST CONFIGURATIONS BY EXPERIMENT")
        print("="*60)
        
        for exp_type in df['experiment'].unique():
            exp_df = df[df['experiment'] == exp_type]
            best_idx = exp_df['accuracy'].idxmax()
            best_config = exp_df.loc[best_idx]
            
            print(f"\n{exp_type.upper()}:")
            print(f"  K: {best_config.get('K', 'N/A')}")
            print(f"  m: {best_config.get('m', 'N/A')}")
            print(f"  T: {best_config.get('T', 'N/A')}")
            print(f"  dim: {best_config.get('dim', 'N/A')}")
            print(f"  Accuracy: {best_config['accuracy']*100:.2f}%")
            print(f"  AUC-ROC: {best_config['auc_roc']:.4f}")


def main():
    """
    Main function to run hyperparameter tuning experiments
    """
    # This assumes you have already prepared your data loaders
    # Replace with your actual data preparation code
    
    print("Hyperparameter Tuning for MoCo Medical Image Classification")
    print("="*60)
    
    # Initialize tuner
    # tuner = HyperparameterTuner(
    #     unlabeled_loader=unlabeled_loader,
    #     train_loader=train_loader,
    #     val_loader=val_loader,
    #     test_loader=test_loader,
    #     device='cuda'
    # )
    
    # Run individual experiments
    # tuner.tune_queue_size(K_values=[2048, 4096, 8192], pretrain_epochs=50)
    # tuner.tune_momentum(m_values=[0.99, 0.995, 0.999], pretrain_epochs=50)
    # tuner.tune_temperature(T_values=[0.05, 0.07, 0.1], pretrain_epochs=50)
    # tuner.tune_projection_dim(dim_values=[64, 128, 256], pretrain_epochs=50)
    # tuner.tune_learning_rate(lr_values=[0.01, 0.03, 0.1], pretrain_epochs=50)
    
    # Or run grid search
    # param_grid = {
    #     'K': [2048, 4096],
    #     'm': [0.99, 0.999],
    #     'T': [0.05, 0.07]
    # }
    # tuner.grid_search(param_grid, pretrain_epochs=50, finetune_epochs=50)
    
    # Export summary
    # tuner.export_summary()
    
    print("\nHyperparameter tuning script ready!")
    print("Uncomment the relevant sections in main() to run experiments.")


if __name__ == '__main__':
    main()
