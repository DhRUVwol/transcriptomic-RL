"""
VAE Architecture Definition
---------------------------
Author: Dhruv Sharma
Description: Defines the Variational Autoencoder (VAE) class and the Loss function (Beta-VAE).
"""

import torch
import torch.nn as nn
import torch.nn.functional as F

class TabularVAE(nn.Module):
    """
    Variational Autoencoder for Tabular Data (e.g., Gene Expression).
    """
    def __init__(self, input_dim: int, latent_dim: int = 20, hidden_dim: int = 256):
        """
        Args:
            input_dim (int): Number of input features (genes).
            latent_dim (int): Dimension of the latent space (Z).
            hidden_dim (int): Dimension of hidden layers.
        """
        super(TabularVAE, self).__init__()
        
        self.input_dim = input_dim
        self.latent_dim = latent_dim

        # Encoder
        self.encoder_body = nn.Sequential(
            nn.Linear(input_dim, hidden_dim),
            nn.BatchNorm1d(hidden_dim),
            nn.LeakyReLU(0.2),
            nn.Linear(hidden_dim, hidden_dim // 2),
            nn.BatchNorm1d(hidden_dim // 2),
            nn.LeakyReLU(0.2)
        )
        
        self.fc_mu = nn.Linear(hidden_dim // 2, latent_dim)
        self.fc_logvar = nn.Linear(hidden_dim // 2, latent_dim)

        # Decoder
        self.decoder_body = nn.Sequential(
            nn.Linear(latent_dim, hidden_dim // 2),
            nn.BatchNorm1d(hidden_dim // 2),
            nn.LeakyReLU(0.2),
            nn.Linear(hidden_dim // 2, hidden_dim),
            nn.BatchNorm1d(hidden_dim),
            nn.LeakyReLU(0.2)
        )
        
        self.fc_out = nn.Linear(hidden_dim, input_dim)
    
    def reparameterize(self, mu: torch.Tensor, logvar: torch.Tensor) -> torch.Tensor:
        """
        Reparameterization trick to sample z from N(mu, var) from N(0,1).
        """
        std = torch.exp(0.5 * logvar)
        eps = torch.randn_like(std)
        return mu + eps * std

    def forward(self, x: torch.Tensor) -> tuple:
        """
        Forward pass.
        Returns:
            recon_x: Reconstructed input.
            mu: Mean of the latent Gaussian.
            logvar: Log variance of the latent Gaussian.
            z: Latent vector.
        """
        enc_out = self.encoder_body(x)
        mu = self.fc_mu(enc_out)
        logvar = self.fc_logvar(enc_out)
        
        z = self.reparameterize(mu, logvar)
        
        dec_out = self.decoder_body(z)
        recon_x = self.fc_out(dec_out)
        
        return recon_x, mu, logvar, z

class VAELoss(nn.Module):
    """
    VAE Loss = Reconstruction Loss + Beta * KL Divergence.
    """
    def __init__(self, beta: float = 1.0):
        super(VAELoss, self).__init__()
        self.beta = beta
        self.mse_loss = nn.MSELoss(reduction='mean') # Mean per batch
        
    def forward(self, recon_x: torch.Tensor, x: torch.Tensor, mu: torch.Tensor, logvar: torch.Tensor) -> dict:
        """
        Computes VAE loss.
        """
        # Reconstruction Loss (MSE)
        recon_loss = self.mse_loss(recon_x, x)
        
        # KL Divergence
        # KL(N(mu, sigma^2) || N(0, 1)) = -0.5 * sum(1 + log(sigma^2) - mu^2 - sigma^2)
        # We take the mean over the batch to match MSE reduction='mean'
        kld_loss = torch.mean(-0.5 * torch.sum(1 + logvar - mu.pow(2) - logvar.exp(), dim=1), dim=0)

        # Total Loss
        total_loss = recon_loss + self.beta * kld_loss
        
        return {
            "loss": total_loss,
            "recon_loss": recon_loss,
            "kld_loss": kld_loss
        }
