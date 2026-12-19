import joblib
import os
from pathlib import Path

# Get current script folder
BASE_DIR = Path(__file__).resolve().parent

# Original model path
original_model = BASE_DIR / "student_model.pkl"

# Compressed model path
compressed_model = BASE_DIR / "student_model_compressed.pkl"

# Load original model
model = joblib.load(original_model)

print("Original model loaded successfully!")

# Compress and save model
joblib.dump(
    model,
    compressed_model,
    compress=3
)

# Calculate file sizes
original_size = os.path.getsize(original_model) / (1024 * 1024)

compressed_size = os.path.getsize(compressed_model) / (1024 * 1024)

print("Original Model Size:", round(original_size, 2), "MB")
print("Compressed Model Size:", round(compressed_size, 2), "MB")

print("Compression completed successfully!")