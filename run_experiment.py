"""
Main Training Script
--------------------
Author: Dhruv Sharma
Description: Trains the VAE model on gene expression data.
Implements KL Annealing, Early Stopping, and Learning Rate Scheduling.
"""

import torch
import torch.optim as optim
from torch.utils.data import DataLoader, random_split
import numpy as np
import argparse
import os

# Import our custom modules (renamed)
from dataset_utils import GeneExpressionDataset
from vae_network import TabularVAE, VAELoss

def train_model(args):
    # 1. Prepare Data
    print(f"Loading data (Mode: {args.mode})...")
    dataset = GeneExpressionDataset(
        n_samples=args.n_samples, 
        n_genes=args.n_genes, 
        top_k_mvg=args.input_dim, 
        mode=args.mode,
        csv_path=args.csv_path,
        clinical_path=args.clinical_path
    )
    
    # Train/Val Split (80/20)
    train_size = int(0.8 * len(dataset))
    val_size = len(dataset) - train_size
    train_dataset, val_dataset = random_split(dataset, [train_size, val_size])
    
    train_loader = DataLoader(train_dataset, batch_size=args.batch_size, shuffle=True, drop_last=True)
    val_loader = DataLoader(val_dataset, batch_size=args.batch_size, shuffle=False)
    
    # 2. Initialize Model & Loss
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Using device: {device}")
    
    model = TabularVAE(input_dim=args.input_dim, latent_dim=args.latent_dim, hidden_dim=args.hidden_dim).to(device)
    loss_fn = VAELoss(beta=args.beta).to(device)
    optimizer = optim.Adam(model.parameters(), lr=args.lr)
    scheduler = optim.lr_scheduler.ReduceLROnPlateau(optimizer, mode='min', factor=0.5, patience=5)
    
    # 3. Training Loop
    best_val_loss = float('inf')
    epochs_no_improve = 0
    history = {'train_loss': [], 'val_loss': [], 'train_recon': [], 'train_kld': []}
    
    print(f"Starting training for {args.epochs} epochs...")
    for epoch in range(args.epochs):
        # KL Annealing Logic
        if args.kl_anneal_epochs > 0:
            # Linear annealing from 0 to args.beta
            loss_fn.beta = args.beta * min(1.0, epoch / args.kl_anneal_epochs)
        else:
            loss_fn.beta = args.beta
            
        model.train()
        train_loss = 0.0
        train_recon = 0.0
        train_kld = 0.0
        
        for batch_data, _ in train_loader:
            batch_data = batch_data.to(device)
            
            optimizer.zero_grad()
            recon_x, mu, logvar, z = model(batch_data)
            loss_dict = loss_fn(recon_x, batch_data, mu, logvar)
            
            loss_dict['loss'].backward()
            optimizer.step()
            
            train_loss += loss_dict['loss'].item()
            train_recon += loss_dict['recon_loss'].item()
            train_kld += loss_dict['kld_loss'].item()
            
        train_loss /= len(train_loader)
        train_recon /= len(train_loader)
        train_kld /= len(train_loader)
        
        # Validation
        model.eval()
        val_loss = 0.0
        with torch.no_grad():
            for batch_data, _ in val_loader:
                batch_data = batch_data.to(device)
                recon_x, mu, logvar, z = model(batch_data)
                loss_dict = loss_fn(recon_x, batch_data, mu, logvar)
                val_loss += loss_dict['loss'].item()
        
        val_loss /= len(val_loader)
        
        history['train_loss'].append(train_loss)
        history['val_loss'].append(val_loss)
        history['train_recon'].append(train_recon)
        history['train_kld'].append(train_kld)
        
        print(f"Epoch {epoch+1}/{args.epochs} | Beta: {loss_fn.beta:.5f} | Train Loss: {train_loss:.4f} (Recon: {train_recon:.4f}, KL: {train_kld:.4f}) | Val Loss: {val_loss:.4f}")
        
        # Learning Rate Schedule
        scheduler.step(val_loss)
        
        # Early Stopping
        if val_loss < best_val_loss:
            best_val_loss = val_loss
            epochs_no_improve = 0
            torch.save(model.state_dict(), args.save_path)
        else:
            epochs_no_improve += 1
            if epochs_no_improve >= args.patience:
                print(f"Early stopping triggered at epoch {epoch+1}")
                break
    
    # Save history
    import json
    history_path = args.save_path.replace(".pth", "_history.json")
    with open(history_path, 'w') as f:
        json.dump(history, f)
    print(f"Training history saved to {history_path}")
                
    return model, history

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Train VAE for Gene Expression")
    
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
    
    # Training params
    parser.add_argument("--batch_size", type=int, default=64, help="Batch size")
    parser.add_argument("--epochs", type=int, default=100, help="Max epochs")
    parser.add_argument("--lr", type=float, default=1e-3, help="Learning rate")
    parser.add_argument("--beta", type=float, default=1.0, help="Target Beta parameter for KL divergence term")
    parser.add_argument("--kl_anneal_epochs", type=int, default=0, help="Number of epochs to anneal beta from 0 to target")
    parser.add_argument("--patience", type=int, default=10, help="Early stopping patience")
    parser.add_argument("--save_path", type=str, default="vae_model.pth", help="Path to save trained model")
    
    args = parser.parse_args()
    
    train_model(args)
