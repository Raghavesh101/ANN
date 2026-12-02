import numpy as np
import os

#experiment configuration
N = 100_000 #number of vectors
D = 128   #dimensions

NUM_QUERIES = 100

np.random.seed(42) #reproducing

# Generate database vectors
X = np.random.randn(N, D).astype(np.float32) #32 bit fp random vectors generated

# Generate the query vectors
Q = np.random.randn(NUM_QUERIES, D).astype(np.float32)

os.makedirs("data", exist_ok=True)

# save datasets
np.save("data/database.npy", X)
np.save("data/queries.npy", Q)


print("Dataset generated successfully!")
print("Database shape:", X.shape)
print("Query shape:", Q.shape)
print("Data type:", X.dtype)

print("Database memory:",
      X.nbytes / (1024**2), "MB")