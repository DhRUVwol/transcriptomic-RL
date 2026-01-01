import pandas as pd
import numpy as np

# Create dummy data: 10 samples, 20 genes
data = np.random.rand(10, 20)
columns = [f"Gene_{i}" for i in range(20)]
df = pd.DataFrame(data, columns=columns)

# Add sample IDs
df.insert(0, "SampleID", [f"Sample_{i}" for i in range(10)])

# Save to CSV
df.to_csv("dummy_expression.csv", index=False)
print("Created dummy_expression.csv")
