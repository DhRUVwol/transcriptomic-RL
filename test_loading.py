from data_loader import GeneExpressionDataset
import torch

def test_loading():
    print("Testing real data loading...")
    # This should auto-detect and drop the first column (SampleID)
    dataset = GeneExpressionDataset(csv_path="dummy_expression.csv", n_genes=20, top_k_mvg=20, mode='real')
    
    print(f"Dataset size: {len(dataset)}")
    sample, label = dataset[0]
    print(f"Sample shape: {sample.shape}")
    
    if sample.shape[0] == 20:
        print("SUCCESS: Data loaded with correct dimensions.")
    else:
        print(f"FAILURE: Expected 20 genes, got {sample.shape[0]}")

if __name__ == "__main__":
    test_loading()
