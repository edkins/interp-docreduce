import numpy as np
import matplotlib.pyplot as plt
from sklearn.metrics import roc_curve
from sklearn.linear_model import LogisticRegression
import torch
import transformers

from code_reload import reload_activations_np, reload_tokens_np

LAYER=13

@torch.no_grad()
def main():
    model = transformers.AutoModelForCausalLM.from_pretrained(
        "google/gemma-3-1b-pt",
        device_map="auto",
        dtype="auto",
    )
    tokenizer = transformers.AutoTokenizer.from_pretrained("google/gemma-3-1b-pt")
    gate_vector = model.model.layers[LAYER].mlp.gate_proj.weight.float().cpu().numpy()
    model = None

    print("Loading...")
    X, y = reload_activations_np(4, quick_for_testing=False)
    print("Done.")

    n_three = np.sum(y==3)
    keeps = np.concatenate([np.where(y==3)[0], np.random.choice(np.where(y==0)[0], size=n_three, replace=False)])
    lr_gate = LogisticRegression(penalty="l1", solver="saga", C=0.003)
    lr_gate.fit(X[keeps] @ gate_vector.T, y[keeps] == 3)

    tokens = reload_tokens_np()
    prev_color = None
    for token, yval, x in zip(tokens, y, X):
        ypred = lr_gate.predict((x @ gate_vector.T).reshape(1,-1)).astype(int).item()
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