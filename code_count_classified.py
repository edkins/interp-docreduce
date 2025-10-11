import os
import numpy as np
import transformers

CLASSIFICATION = f"activations/codeparrot_python_classification.npz"

def main():
    classifications = np.load(CLASSIFICATION)

if __name__ == "__main__":
    main()