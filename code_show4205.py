import numpy as np
import matplotlib.pyplot as plt
from sklearn.metrics import roc_curve
import torch
import transformers

from code_reload import reload_activations_np, reload_tokens_np

LAYER=13
NEURON=4205

@torch.no_grad()
def main():
    model = transformers.AutoModelForCausalLM.from_pretrained(
        "google/gemma-3-1b-pt",
        device_map="auto",
        dtype="auto",
    )
    tokenizer = transformers.AutoTokenizer.from_pretrained("google/gemma-3-1b-pt")
    gate_vector = model.model.layers[LAYER].mlp.gate_proj.weight[NEURON,:].float().cpu().numpy()

    print("Loading...")
    X, y = reload_activations_np(4, quick_for_testing=False)
    print("Done.")

    keeps = np.logical_or(y == 0, y == 3)
    roc = roc_curve(y[keeps] == 3, X[keeps] @ gate_vector)
    keep_thresh = 0
    for fpr, tpr, thresh in zip(*roc):
        if tpr > 0.5:
            print(f"fpr {fpr:.3f} tpr {tpr:.3f} thresh {thresh:.3f}")
            keep_thresh = thresh
            break
        # print(f"{fpr:.3f} {tpr:.3f} {fpr+tpr:.3f} {thresh:.3f}")

    print(f"keep_thresh {keep_thresh}")
    y_pred = ((X @ gate_vector) > keep_thresh).astype(int)

    tokens = reload_tokens_np()
    print(tokens.shape, y.shape, y_pred.shape)
    prev_color = None
    for token, yval, ypred in zip(tokens, y, y_pred):
        token_str = tokenizer.decode(int(token))
        if yval == 0 and ypred == 0:
            color = "34;49"    # true negative, blue
        elif yval == 0 and ypred == 1:
            color = "31;49"    # false positive, red
        elif yval == 1:
            color = "37;49"     # don't care about natural language comments
        elif yval == 2:
            color = "37;49"     # don't care about strings
        elif yval == 3 and ypred == 1:
            color = "37;42"    # true positive, highlighted green
        elif yval == 3 and ypred == 0:
            color = "37;41"    # false negative, highlighted red
        else:
            raise Exception(f"bad yval or ypred {yval} {ypred}")
        
        if color != prev_color:
            print(f"\33[{color}m", end="")
            prev_color = color
        print(token_str, end="")
    print("\33[m")


if __name__ == "__main__":
    main()