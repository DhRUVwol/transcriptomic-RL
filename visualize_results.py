"""
Results Visualization and Analysis
----------------------------------
Author: Dhruv Sharma
Description: Loads a trained model and generates UMAP plots, Loss curves, and calculates R^2 metrics.
"""

import torch
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import umap
from sklearn.metrics import r2_score
import json
import os

from dataset_utils import GeneExpressionDataset
from vae_network import TabularVAE


def extract_latent_vectors(model, dataset, device):
    """
    Passes data through the encoder to get latent Z vectors.
    Also returns original data and reconstructed data for R^2 calculation.
    """
    model.eval()
    dataloader = DataLoader(dataset, batch_size=256, shuffle=False)
    
    latent_vectors = []
    labels = []
    original_data = []
    recon_data = []
    
    with torch.no_grad():
        for batch_data, batch_labels in dataloader:
            batch_data = batch_data.to(device)
            recon_x, _, _, z = model(batch_data)
            
            latent_vectors.append(z.cpu().numpy())
            labels.append(batch_labels.numpy())
            original_data.append(batch_data.cpu().numpy())
            recon_data.append(recon_x.cpu().numpy())
            
    latent_vectors = np.concatenate(latent_vectors, axis=0)
    labels = np.concatenate(labels, axis=0)
    original_data = np.concatenate(original_data, axis=0)
    recon_data = np.concatenate(recon_data, axis=0)
    
    return latent_vectors, labels, original_data, recon_data

def plot_loss_curves(history_path):
    """
    Plots training history (Loss curves).
    """
    if not os.path.exists(history_path):
        print(f"History file not found: {history_path}")
        return

    with open(history_path, 'r') as f:
        history = json.load(f)
    
    epochs = range(1, len(history['train_loss']) + 1)
    
    plt.figure(figsize=(15, 5))
    
    # 1. Total Loss
    plt.subplot(1, 3, 1)
    plt.plot(epochs, history['train_loss'], label='Train')
    plt.plot(epochs, history['val_loss'], label='Val')
    plt.title('Total Loss')
    plt.xlabel('Epochs')
    plt.ylabel('Loss')
    plt.legend()
    
    # 2. Reconstruction Loss
    plt.subplot(1, 3, 2)
    plt.plot(epochs, history['train_recon'], label='Train Recon')
    plt.title('Reconstruction Loss')
    plt.xlabel('Epochs')
    
    # 3. KL Divergence
    plt.subplot(1, 3, 3)
    plt.plot(epochs, history['train_kld'], label='Train KL')
    plt.title('KL Divergence')
    plt.xlabel('Epochs')
    
    plt.tight_layout()
    plt.savefig('loss_curves.png')
    print("Loss curves saved to loss_curves.png")

def calculate_r2(original, reconstructed):
    """
    Calculates R^2 score for reconstruction.
    """
    # Flatten for global R^2 or average across features
    # r2_score expects (n_samples, n_features)
    score = r2_score(original, reconstructed, multioutput='variance_weighted')
    print(f"Reconstruction R² Score (Variance Weighted): {score:.4f}")
    return score

def plot_umap(latent_vectors, labels, save_path="umap_plot.png"):
    """
    Runs UMAP on latent vectors and plots them.
    """
    print("Running UMAP...")
    reducer = umap.UMAP(n_neighbors=15, min_dist=0.1, n_components=2, random_state=42)
    embedding = reducer.fit_transform(latent_vectors)
    
    plt.figure(figsize=(10, 8))
    sns.scatterplot(
        x=embedding[:, 0], 
        y=embedding[:, 1], 
        hue=labels, 
        palette="viridis", 
        s=50, 
        alpha=0.8,
        legend="full"
    )
    plt.title("UMAP Projection of VAE Latent Space", fontsize=15)
    plt.xlabel("UMAP 1")
    plt.ylabel("UMAP 2")
    plt.legend(title="Cluster", bbox_to_anchor=(1.05, 1), loc='upper left')
    plt.tight_layout()
    plt.savefig(save_path)
    print(f"UMAP plot saved to {save_path}")

import argparse

def main():
    parser = argparse.ArgumentParser(description="Analyze VAE for Gene Expression")
    
    # Data params
    parser.add_argument("--n_samples", type=int, default=1000, help="Number of synthetic samples")
    parser.add_argument("--n_genes", type=int, default=5000, help="Number of genes (features)")
    parser.add_argument("--input_dim", type=int, default=2000, help="Input dim (after MVG selection)")
    parser.add_argument("--mode", type=str, default="synthetic", choices=["synthetic", "real", "tcga"], help="Data mode")
    parser.add_argument("--csv_path", type=str, default=None, help="Path to expression CSV (or .gz for TCGA)")
    parser.add_argument("--clinical_path", type=str, default=None, help="Path to clinical metadata (for TCGA)")

    # Model params
    parser.add_argument("--latent_dim", type=int, default=20, help="Latent dimension size")
    parser.add_argument("--hidden_dim", type=int, default=256, help="Hidden layer size")
    parser.add_argument("--save_path", type=str, default="vae_model.pth", help="Path to load trained model")
    
    args = parser.parse_args()
    
    # Parameters
    history_path = args.save_path.replace(".pth", "_history.json")
    
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Using device: {device}")
    
    # Load Data 
    # Note: We must use the same params (mvg, mode) as training to ensure model weights match input dim
    dataset = GeneExpressionDataset(
        n_samples=args.n_samples, 
        n_genes=args.n_genes, 
        top_k_mvg=args.input_dim, 
        mode=args.mode,
        csv_path=args.csv_path,
        clinical_path=args.clinical_path
    )
    
    # Load Model
    model = TabularVAE(input_dim=args.input_dim, latent_dim=args.latent_dim, hidden_dim=args.hidden_dim).to(device)
    if os.path.exists(args.save_path):
        model.load_state_dict(torch.load(args.save_path, map_location=device))
        print("Model loaded.")
    else:
        print(f"Model file not found at {args.save_path}. Please train the model first.")
        return

    # Extract Latent Vectors & Data for R^2
    z, labels, orig, recon = extract_latent_vectors(model, dataset, device)
    
    # Calculate R^2
    calculate_r2(orig, recon)
    
    # Plot Loss Curves
    plot_loss_curves(history_path)
    
    # Plot UMAP
    plot_umap(z, labels)

if __name__ == "__main__":
    import os
    main()
