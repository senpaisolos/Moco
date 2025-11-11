"""
Grad-CAM Visualization for MoCo Medical Image Classification

This module provides comprehensive attention visualization tools using Gradient-weighted
Class Activation Mapping (Grad-CAM) to understand what regions the model focuses on
when making predictions for chest X-ray classification.

Author: GROUP 12
Date: Fall 2023
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np
import matplotlib.pyplot as plt
import cv2
from PIL import Image
import os


class GradCAM:
    """
    Gradient-weighted Class Activation Mapping (Grad-CAM)
    
    Reference: Selvaraju et al., "Grad-CAM: Visual Explanations from Deep Networks
               via Gradient-based Localization"
    """
    def __init__(self, model, target_layer):
        """
        Args:
            model: Trained neural network model
            target_layer: The layer to visualize (typically last conv layer)
        """
        self.model = model
        self.target_layer = target_layer
        self.gradients = None
        self.activations = None
        
        # Register forward and backward hooks
        self.forward_hook = target_layer.register_forward_hook(self.save_activation)
        self.backward_hook = target_layer.register_full_backward_hook(self.save_gradient)
    
    def save_activation(self, module, input, output):
        """Hook to save forward activation"""
        self.activations = output.detach()
    
    def save_gradient(self, module, grad_input, grad_output):
        """Hook to save backward gradient"""
        self.gradients = grad_output[0].detach()
    
    def remove_hooks(self):
        """Remove registered hooks"""
        self.forward_hook.remove()
        self.backward_hook.remove()
    
    def generate_cam(self, input_image, target_class=None):
        """
        Generate Class Activation Map
        
        Args:
            input_image: Input tensor [1, C, H, W]
            target_class: Target class index (if None, uses predicted class)
        
        Returns:
            cam: Class activation map [H, W]
            pred_class: Predicted class index
        """
        self.model.eval()
        
        # Forward pass
        output = self.model(input_image)
        
        # Get predicted class if not specified
        if target_class is None:
            target_class = output.argmax(dim=1).item()
        
        pred_class = target_class
        
        # Backward pass for target class
        self.model.zero_grad()
        
        # Create one-hot encoded target
        one_hot = torch.zeros_like(output)
        one_hot[0, target_class] = 1
        
        output.backward(gradient=one_hot)
        
        # Get gradients and activations
        gradients = self.gradients[0]  # [C, H, W]
        activations = self.activations[0]  # [C, H, W]
        
        # Global average pooling of gradients (weights)
        weights = gradients.mean(dim=(1, 2), keepdim=True)  # [C, 1, 1]
        
        # Weighted combination of activation maps
        cam = (weights * activations).sum(dim=0)  # [H, W]
        
        # Apply ReLU (only positive contributions)
        cam = F.relu(cam)
        
        # Normalize to [0, 1]
        if cam.max() > 0:
            cam = cam - cam.min()
            cam = cam / cam.max()
        
        return cam.cpu().numpy(), pred_class
    
    def generate_guided_backprop(self, input_image, target_class=None):
        """
        Generate Guided Backpropagation visualization
        
        Args:
            input_image: Input tensor [1, C, H, W]
            target_class: Target class index
        
        Returns:
            guided_bp: Guided backpropagation result
        """
        self.model.eval()
        
        # Ensure input requires gradient
        input_image.requires_grad = True
        
        # Forward pass
        output = self.model(input_image)
        
        if target_class is None:
            target_class = output.argmax(dim=1).item()
        
        # Backward pass
        self.model.zero_grad()
        one_hot = torch.zeros_like(output)
        one_hot[0, target_class] = 1
        output.backward(gradient=one_hot)
        
        # Get gradients
        guided_bp = input_image.grad.data[0].cpu().numpy()
        
        # Apply ReLU to gradients (guided backprop)
        guided_bp = np.maximum(guided_bp, 0)
        
        # Normalize
        if guided_bp.max() > 0:
            guided_bp = guided_bp / guided_bp.max()
        
        return guided_bp


class GradCAMPlusPlus(GradCAM):
    """
    Grad-CAM++ - improved version with better localization
    
    Reference: Chattopadhay et al., "Grad-CAM++: Generalized Gradient-based
               Visual Explanations for Deep Convolutional Networks"
    """
    def generate_cam(self, input_image, target_class=None):
        """
        Generate Grad-CAM++ activation map
        """
        self.model.eval()
        
        output = self.model(input_image)
        
        if target_class is None:
            target_class = output.argmax(dim=1).item()
        
        pred_class = target_class
        
        self.model.zero_grad()
        one_hot = torch.zeros_like(output)
        one_hot[0, target_class] = 1
        output.backward(gradient=one_hot, retain_graph=True)
        
        gradients = self.gradients[0]  # [C, H, W]
        activations = self.activations[0]  # [C, H, W]
        
        # Compute alpha weights
        numerator = gradients.pow(2)
        denominator = 2 * gradients.pow(2) + \
                     (activations * gradients.pow(3)).sum(dim=(1, 2), keepdim=True)
        
        denominator = torch.where(
            denominator != 0,
            denominator,
            torch.ones_like(denominator)
        )
        
        alpha = numerator / (denominator + 1e-7)
        
        # Weighted combination
        weights = (alpha * F.relu(gradients)).sum(dim=(1, 2), keepdim=True)
        cam = (weights * activations).sum(dim=0)
        
        cam = F.relu(cam)
        
        if cam.max() > 0:
            cam = cam - cam.min()
            cam = cam / cam.max()
        
        return cam.cpu().numpy(), pred_class


def visualize_gradcam(model, image_tensor, true_label, device='cuda',
                     classes=['COVID', 'Lung_Opacity', 'Normal', 'Viral Pneumonia'],
                     use_gradcam_pp=False, save_path=None):
    """
    Comprehensive Grad-CAM visualization
    
    Args:
        model: Trained model
        image_tensor: Input image tensor [C, H, W]
        true_label: Ground truth label
        device: Device to run on
        classes: List of class names
        use_gradcam_pp: Use Grad-CAM++ instead of Grad-CAM
        save_path: Path to save visualization
    
    Returns:
        fig: Matplotlib figure object
    """
    # Get the last convolutional layer
    if hasattr(model, 'encoder'):
        # For LinearClassifier with frozen encoder
        if hasattr(model.encoder, 'layer4'):
            target_layer = model.encoder.layer4[-1]
            if hasattr(target_layer, 'conv2'):
                target_layer = target_layer.conv2
        else:
            target_layer = list(model.encoder.modules())[-2]
    else:
        # For regular model
        if hasattr(model, 'layer4'):
            target_layer = model.layer4[-1]
            if hasattr(target_layer, 'conv2'):
                target_layer = target_layer.conv2
        else:
            target_layer = list(model.modules())[-2]
    
    # Initialize Grad-CAM
    if use_gradcam_pp:
        gradcam = GradCAMPlusPlus(model, target_layer)
    else:
        gradcam = GradCAM(model, target_layer)
    
    # Prepare input
    input_tensor = image_tensor.unsqueeze(0).to(device)
    
    # Generate CAM
    cam, pred_label = gradcam.generate_cam(input_tensor)
    
    # Remove hooks
    gradcam.remove_hooks()
    
    # Denormalize image for visualization
    img_np = image_tensor.squeeze().cpu().numpy()
    
    # Resize CAM to match image size
    H, W = img_np.shape
    cam_resized = cv2.resize(cam, (W, H))
    
    # Create heatmap
    heatmap = cv2.applyColorMap(np.uint8(255 * cam_resized), cv2.COLORMAP_JET)
    heatmap = cv2.cvtColor(heatmap, cv2.COLOR_BGR2RGB)
    
    # Normalize image to [0, 1]
    img_display = (img_np - img_np.min()) / (img_np.max() - img_np.min())
    
    # Create overlay
    img_rgb = np.stack([img_display] * 3, axis=-1)
    overlay = heatmap.astype(np.float32) / 255
    superimposed = 0.6 * img_rgb + 0.4 * overlay
    superimposed = np.clip(superimposed, 0, 1)
    
    # Create visualization
    fig, axes = plt.subplots(1, 4, figsize=(20, 5))
    
    # Original image
    axes[0].imshow(img_display, cmap='gray')
    axes[0].set_title('Original X-Ray', fontsize=14, fontweight='bold')
    axes[0].axis('off')
    
    # Grad-CAM heatmap
    axes[1].imshow(cam_resized, cmap='jet')
    axes[1].set_title('Grad-CAM Heatmap', fontsize=14, fontweight='bold')
    axes[1].axis('off')
    
    # Overlay
    axes[2].imshow(superimposed)
    axes[2].set_title('Grad-CAM Overlay', fontsize=14, fontweight='bold')
    axes[2].axis('off')
    
    # Prediction info
    axes[3].axis('off')
    info_text = f"True Label:\n{classes[true_label]}\n\n"
    info_text += f"Predicted Label:\n{classes[pred_label]}\n\n"
    
    if true_label == pred_label:
        info_text += "✓ Correct Prediction"
        color = 'green'
    else:
        info_text += "✗ Incorrect Prediction"
        color = 'red'
    
    axes[3].text(0.5, 0.5, info_text, fontsize=16, ha='center', va='center',
                transform=axes[3].transAxes, bbox=dict(boxstyle='round', 
                facecolor='wheat', alpha=0.5), color=color, fontweight='bold')
    
    method_name = 'Grad-CAM++' if use_gradcam_pp else 'Grad-CAM'
    plt.suptitle(f'{method_name} Visualization for Medical Image Classification', 
                fontsize=16, fontweight='bold')
    plt.tight_layout()
    
    if save_path:
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
        print(f"Visualization saved to: {save_path}")
    
    return fig


def batch_visualize_gradcam(model, data_loader, device='cuda', num_samples=10,
                           classes=['COVID', 'Lung_Opacity', 'Normal', 'Viral Pneumonia'],
                           save_dir='./gradcam_results'):
    """
    Generate Grad-CAM visualizations for multiple samples
    
    Args:
        model: Trained model
        data_loader: DataLoader with test samples
        device: Device to run on
        num_samples: Number of samples to visualize
        classes: List of class names
        save_dir: Directory to save results
    """
    os.makedirs(save_dir, exist_ok=True)
    
    model.eval()
    
    images, labels = next(iter(data_loader))
    
    num_samples = min(num_samples, len(images))
    
    print(f"\nGenerating Grad-CAM visualizations for {num_samples} samples...")
    
    for i in range(num_samples):
        img = images[i]
        true_label = labels[i].item()
        
        print(f"\nProcessing sample {i+1}/{num_samples}...")
        
        # Generate visualization
        save_path = os.path.join(save_dir, f'gradcam_sample_{i+1}.png')
        fig = visualize_gradcam(model, img, true_label, device=device,
                               classes=classes, save_path=save_path)
        plt.close(fig)
    
    print(f"\nAll visualizations saved to: {save_dir}")


def compare_gradcam_methods(model, image_tensor, true_label, device='cuda',
                           classes=['COVID', 'Lung_Opacity', 'Normal', 'Viral Pneumonia'],
                           save_path=None):
    """
    Compare Grad-CAM and Grad-CAM++ side by side
    
    Args:
        model: Trained model
        image_tensor: Input image tensor
        true_label: Ground truth label
        device: Device to run on
        classes: List of class names
        save_path: Path to save comparison
    """
    # Get target layer
    if hasattr(model, 'encoder'):
        if hasattr(model.encoder, 'layer4'):
            target_layer = model.encoder.layer4[-1]
            if hasattr(target_layer, 'conv2'):
                target_layer = target_layer.conv2
        else:
            target_layer = list(model.encoder.modules())[-2]
    else:
        if hasattr(model, 'layer4'):
            target_layer = model.layer4[-1]
            if hasattr(target_layer, 'conv2'):
                target_layer = target_layer.conv2
        else:
            target_layer = list(model.modules())[-2]
    
    # Generate both CAMs
    gradcam = GradCAM(model, target_layer)
    input_tensor = image_tensor.unsqueeze(0).to(device)
    cam1, pred1 = gradcam.generate_cam(input_tensor)
    gradcam.remove_hooks()
    
    gradcam_pp = GradCAMPlusPlus(model, target_layer)
    cam2, pred2 = gradcam_pp.generate_cam(input_tensor)
    gradcam_pp.remove_hooks()
    
    # Prepare image
    img_np = image_tensor.squeeze().cpu().numpy()
    H, W = img_np.shape
    
    # Resize CAMs
    cam1_resized = cv2.resize(cam1, (W, H))
    cam2_resized = cv2.resize(cam2, (W, H))
    
    # Normalize image
    img_display = (img_np - img_np.min()) / (img_np.max() - img_np.min())
    
    # Create overlays
    heatmap1 = cv2.applyColorMap(np.uint8(255 * cam1_resized), cv2.COLORMAP_JET)
    heatmap1 = cv2.cvtColor(heatmap1, cv2.COLOR_BGR2RGB) / 255
    
    heatmap2 = cv2.applyColorMap(np.uint8(255 * cam2_resized), cv2.COLORMAP_JET)
    heatmap2 = cv2.cvtColor(heatmap2, cv2.COLOR_BGR2RGB) / 255
    
    img_rgb = np.stack([img_display] * 3, axis=-1)
    overlay1 = 0.6 * img_rgb + 0.4 * heatmap1
    overlay2 = 0.6 * img_rgb + 0.4 * heatmap2
    
    # Visualize comparison
    fig, axes = plt.subplots(2, 3, figsize=(18, 12))
    
    # Row 1: Grad-CAM
    axes[0, 0].imshow(img_display, cmap='gray')
    axes[0, 0].set_title('Original X-Ray', fontsize=12, fontweight='bold')
    axes[0, 0].axis('off')
    
    axes[0, 1].imshow(cam1_resized, cmap='jet')
    axes[0, 1].set_title('Grad-CAM Heatmap', fontsize=12, fontweight='bold')
    axes[0, 1].axis('off')
    
    axes[0, 2].imshow(np.clip(overlay1, 0, 1))
    axes[0, 2].set_title('Grad-CAM Overlay', fontsize=12, fontweight='bold')
    axes[0, 2].axis('off')
    
    # Row 2: Grad-CAM++
    axes[1, 0].imshow(img_display, cmap='gray')
    axes[1, 0].set_title('Original X-Ray', fontsize=12, fontweight='bold')
    axes[1, 0].axis('off')
    
    axes[1, 1].imshow(cam2_resized, cmap='jet')
    axes[1, 1].set_title('Grad-CAM++ Heatmap', fontsize=12, fontweight='bold')
    axes[1, 1].axis('off')
    
    axes[1, 2].imshow(np.clip(overlay2, 0, 1))
    axes[1, 2].set_title('Grad-CAM++ Overlay', fontsize=12, fontweight='bold')
    axes[1, 2].axis('off')
    
    plt.suptitle(f'Comparison: Grad-CAM vs Grad-CAM++\nTrue: {classes[true_label]} | Pred: {classes[pred1]}',
                fontsize=16, fontweight='bold')
    plt.tight_layout()
    
    if save_path:
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
        print(f"Comparison saved to: {save_path}")
    
    return fig


def analyze_attention_statistics(model, data_loader, device='cuda', 
                                 classes=['COVID', 'Lung_Opacity', 'Normal', 'Viral Pneumonia']):
    """
    Analyze attention statistics across the dataset
    
    Args:
        model: Trained model
        data_loader: DataLoader with samples
        device: Device to run on
        classes: List of class names
    
    Returns:
        stats: Dictionary with attention statistics per class
    """
    print("\nAnalyzing attention patterns across dataset...")
    
    # Get target layer
    if hasattr(model, 'encoder'):
        target_layer = model.encoder.layer4[-1].conv2
    else:
        target_layer = model.layer4[-1].conv2
    
    gradcam = GradCAM(model, target_layer)
    
    stats = {cls: {'attention_centers': [], 'attention_spread': [], 
                   'max_attention': []} for cls in classes}
    
    model.eval()
    
    for images, labels in data_loader:
        for img, label in zip(images, labels):
            input_tensor = img.unsqueeze(0).to(device)
            cam, _ = gradcam.generate_cam(input_tensor)
            
            # Calculate statistics
            center_y, center_x = np.unravel_index(cam.argmax(), cam.shape)
            spread = np.std(cam)
            max_attention = cam.max()
            
            class_name = classes[label.item()]
            stats[class_name]['attention_centers'].append((center_x, center_y))
            stats[class_name]['attention_spread'].append(spread)
            stats[class_name]['max_attention'].append(max_attention)
    
    gradcam.remove_hooks()
    
    # Visualize statistics
    fig, axes = plt.subplots(1, 3, figsize=(18, 5))
    
    # Plot 1: Attention center distribution
    for cls in classes:
        centers = np.array(stats[cls]['attention_centers'])
        if len(centers) > 0:
            axes[0].scatter(centers[:, 0], centers[:, 1], label=cls, alpha=0.5)
    axes[0].set_title('Attention Center Distribution', fontsize=14)
    axes[0].set_xlabel('X Position')
    axes[0].set_ylabel('Y Position')
    axes[0].legend()
    axes[0].grid(True, alpha=0.3)
    
    # Plot 2: Attention spread
    spread_data = [stats[cls]['attention_spread'] for cls in classes]
    axes[1].boxplot(spread_data, labels=classes)
    axes[1].set_title('Attention Spread Distribution', fontsize=14)
    axes[1].set_ylabel('Standard Deviation')
    axes[1].tick_params(axis='x', rotation=45)
    axes[1].grid(True, alpha=0.3, axis='y')
    
    # Plot 3: Max attention
    max_data = [stats[cls]['max_attention'] for cls in classes]
    axes[2].boxplot(max_data, labels=classes)
    axes[2].set_title('Maximum Attention Value', fontsize=14)
    axes[2].set_ylabel('Max Attention')
    axes[2].tick_params(axis='x', rotation=45)
    axes[2].grid(True, alpha=0.3, axis='y')
    
    plt.tight_layout()
    plt.savefig('attention_statistics.png', dpi=300)
    plt.show()
    
    return stats


def main():
    """
    Example usage of Grad-CAM visualization tools
    """
    print("Grad-CAM Visualization Module")
    print("="*60)
    print("\nThis module provides tools for visualizing model attention:")
    print("1. GradCAM - Standard Grad-CAM visualization")
    print("2. GradCAMPlusPlus - Improved localization")
    print("3. batch_visualize_gradcam - Process multiple samples")
    print("4. compare_gradcam_methods - Side-by-side comparison")
    print("5. analyze_attention_statistics - Dataset-wide analysis")
    print("\nReady to use with your trained models!")


if __name__ == '__main__':
    main()
