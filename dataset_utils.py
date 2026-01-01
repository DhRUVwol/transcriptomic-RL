"""
Data Loading and Processing Utils
---------------------------------
Author: Dhruv Sharma
Description: Handles loading of TCGA/CSV data, preprocessing (MVG selection), and PyTorch Dataset creation.
"""

import torch
from torch.utils.data import Dataset
import numpy as np
import pandas as pd
import os
from typing import Tuple, Optional
from sklearn.datasets import make_blobs
from sklearn.preprocessing import StandardScaler, LabelEncoder

class GeneExpressionDataset(Dataset):
    """
    Dataset class for Gene Expression data.
    Supports synthetic, CSV, and TCGA modes.
    """
    def __init__(self, 
                 csv_path: Optional[str] = None,
                 clinical_path: Optional[str] = None,
                 n_samples: int = 1000, 
                 n_genes: int = 5000, 
                 n_clusters: int = 5,
                 top_k_mvg: int = 2000,
                 mode: str = 'synthetic'):
        """
        Args:
            csv_path (str, optional): Path to expression data (CSV or TCGA .gz).
            clinical_path (str, optional): Path to clinical metadata (for TCGA).
            n_samples (int): Number of samples to generate (synthetic mode).
            n_genes (int): Number of genes (features) to generate (synthetic mode).
            n_clusters (int): Number of clusters for synthetic data.
            top_k_mvg (int): Number of most variable genes to keep.
            mode (str): 'synthetic', 'real' (CSV), or 'tcga'.
        """
        self.mode = mode
        self.top_k_mvg = top_k_mvg
        self.label_encoder = LabelEncoder()
        
        if self.mode == 'synthetic':
            self.data, self.labels = self.generate_synthetic_data(n_samples, n_genes, n_clusters)
        elif self.mode == 'real':
            if csv_path is None:
                raise ValueError("csv_path must be provided for real data mode")
            self.load_csv(csv_path)
            self.labels = np.zeros(self.data.shape[0]) # Dummy labels if not available
        elif self.mode == 'tcga':
            if csv_path is None or clinical_path is None:
                raise ValueError("Both csv_path (expression) and clinical_path must be provided for TCGA mode")
            self.load_tcga(csv_path, clinical_path)
        else:
            raise ValueError("Mode must be 'synthetic', 'real', or 'tcga'")

        # Preprocessing: Select Top K MVGs
        self.data = self.select_mvg(self.data, self.top_k_mvg)
        
        # Standardization (Z-score normalization)
        self.scaler = StandardScaler()
        self.data = self.scaler.fit_transform(self.data)
        
        # Convert to PyTorch tensors
        self.data = torch.FloatTensor(self.data)
        self.labels = torch.LongTensor(self.labels)

    def generate_synthetic_data(self, n_samples: int, n_genes: int, n_clusters: int) -> Tuple[np.ndarray, np.ndarray]:
        """
        Generates synthetic gene expression data using Gaussian blobs.
        """
        print(f"Generating synthetic data: {n_samples} samples, {n_genes} genes, {n_clusters} clusters.")
        data, labels = make_blobs(n_samples=n_samples, n_features=n_genes, centers=n_clusters, random_state=42)
        # Simulate counts (ensure non-negative) and log-transform approximation
        data = np.abs(data) 
        return data, labels

    def load_csv(self, csv_path: str):
        """
        Loads real data from CSV.
        Expected format: Rows = Samples, Columns = Genes.
        First row should be header (Gene names).
        If the first column appears to be sample IDs (strings), it is dropped.
        """
        if not os.path.exists(csv_path):
            raise FileNotFoundError(f"CSV file not found at: {csv_path}")

        print(f"Loading data from {csv_path}...")
        try:
            df = pd.read_csv(csv_path)
            
            # Check for non-numeric first column (Sample IDs)
            if df.shape[1] > 1 and df.iloc[:, 0].dtype == object:
                print("Detected non-numeric first column (assuming Sample IDs). Dropping it.")
                df = df.iloc[:, 1:]
                
            # Ensure all data is numeric
            self.data = df.values.astype(np.float32)
            
            # Check for NaNs
            if np.isnan(self.data).any():
                print("Warning: NaNs detected in data. Filling with 0.")
                self.data = np.nan_to_num(self.data)
                
            print(f"Loaded real data: {self.data.shape[0]} samples, {self.data.shape[1]} genes.")
            
        except Exception as e:
            raise RuntimeError(f"Failed to load CSV: {str(e)}")

    def load_tcga(self, expression_path: str, clinical_path: str):
        """
        Loads and processes TCGA data.
        1. Reads Expression Matrix (Genes x Samples) -> Transposes to (Samples x Genes).
        2. Reads Clinical Matrix -> Extracts PAM50 subtypes.
        3. Merges on Sample ID.
        """
        print(f"Loading TCGA Expression from {expression_path}...")
        # TCGA format: Index=Gene, Cols=Samples. Tab-separated on .gz
        try:
            expr_df = pd.read_csv(expression_path, sep='\t', index_col=0, compression='gzip')
        except Exception as e: # Fallback if not gzip or other error
             print(f"Gzip read failed ({e}), trying plain read...")
             expr_df = pd.read_csv(expression_path, sep='\t', index_col=0)

        # Transpose to Samples x Genes
        expr_df = expr_df.T 
        print(f"Expression Data Loaded: {expr_df.shape[0]} samples, {expr_df.shape[1]} genes.")

        print(f"Loading TCGA Clinical from {clinical_path}...")
        clin_df = pd.read_csv(clinical_path, sep='\t', index_col=0)
        
        # Filter for PAM50 column
        target_col = 'PAM50_mRNA_nature2012'
        if target_col not in clin_df.columns:
            print(f"Warning: {target_col} not found in clinical data. Using dummy labels.")
            self.labels = np.zeros(expr_df.shape[0])
            self.data = expr_df.values.astype(np.float32)
        else:
            # Merge Expression and Clinical on index (Sample ID)
            # Inner join to keep only samples with both expression and subtype info
            merged_df = expr_df.join(clin_df[[target_col]], how='inner')
            print(f"Merged Data (Matched Samples): {merged_df.shape[0]} samples.")
            
            # Drop rows with missing PAM50 labels
            merged_df = merged_df.dropna(subset=[target_col])
            print(f"Data after dropping missing labels: {merged_df.shape[0]} samples.")
            
            # Extract Data and Labels
            self.data = merged_df.drop(columns=[target_col]).values.astype(np.float32)
            raw_labels = merged_df[target_col].values
            
            # Encode Labels
            self.labels = self.label_encoder.fit_transform(raw_labels)
            print(f"Classes found: {list(self.label_encoder.classes_)}")

        # Handle NaNs in expression data
        if np.isnan(self.data).any():
            print("Warning: NaNs in expression data. Imputing with 0.")
            self.data = np.nan_to_num(self.data)
    
    def select_mvg(self, data: np.ndarray, k: int) -> np.ndarray:
        """
        Selects the top K most variable genes.
        """
        if data.shape[1] <= k:
            return data
            
        variances = np.var(data, axis=0)
        sorted_indices = np.argsort(variances)[::-1]
        top_indices = sorted_indices[:k]
        print(f"Selected top {k} most variable genes.")
        return data[:, top_indices]

    def __len__(self):
        return len(self.data)

    def __getitem__(self, idx):
        return self.data[idx], self.labels[idx]
