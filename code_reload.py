import os
from typing import Literal
import numpy as np

LAYER = 13
CLASSIFICATION = f"activations/codeparrot_python_classification.npz"

def reload_tokens_np() -> np.ndarray:
    classifications = np.load(CLASSIFICATION)
    return classifications["tokens"]

def reload_activations_np(
        n_classes: int = 2,
        quick_for_testing: bool = False,
        place: Literal["residpa","ffinp"] = "ffinp") -> tuple[np.ndarray, np.ndarray]:
    paths = []
    activations_dir = f"activations/codeparrot_python_{place}{LAYER}"
    with os.scandir(activations_dir) as entries:
        for entry in entries:
            if entry.is_file() and entry.name.endswith(f".npz"):
                paths.append(entry.path)
    
    classifications = np.load(CLASSIFICATION)
    if quick_for_testing:
        n_tokens = classifications["doc_starts"][20]
        n_paths = 1
    else:
        n_tokens = classifications["comments"].shape[0]
        n_paths = len(paths)
    
    X = np.zeros((n_tokens, 1152), dtype=np.float32)
    for path in sorted(paths)[:n_paths]:
        data = np.load(path)
        print(path)
        for key, value in data.items():
            doc_number = int(key)
            doc_start = classifications["doc_starts"][doc_number]
            doc_len = classifications["doc_lens"][doc_number]
            assert doc_start + doc_len <= n_tokens
            assert value.shape[0] == doc_len
            X[doc_start:doc_start+doc_len,:] = value

    match n_classes:
        case 2:
            y = classifications["comments"]
        case 3:
            y = classifications["comments"] + 2*(classifications["strings"] & ~classifications["comments"])
        case 4:
            y = classifications["comments"] + 2*(classifications["strings"] & ~classifications["comments"]) + 2*classifications["commented_code"]
        case _:
            raise ValueError("n_classes must be 2, 3, or 4")
        
    if quick_for_testing:
        y = y[:n_tokens]

    return X, y

def main():
    print("Loading...")
    X, y = reload_activations_np()
    print("Done.")
    print("n_tokens", y.shape, "n_comment", y.sum())

if __name__ == "__main__":
    main()