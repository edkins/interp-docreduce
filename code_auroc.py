import numpy as np
import matplotlib.pyplot as plt
from sklearn.metrics import roc_auc_score
import torch
import transformers

from code_reload import reload_activations_np

LAYER=13

def abs_roc_auc_score(y_true: np.ndarray, y_score: np.ndarray) -> float:
    auc = roc_auc_score(y_true, y_score)
    return max(float(auc), float(1-auc))

@torch.no_grad()
def main():
    model = transformers.AutoModelForCausalLM.from_pretrained(
        "google/gemma-3-1b-pt",
        device_map="auto",
        dtype="auto",
    )
    gate_matrix = model.model.layers[LAYER].mlp.gate_proj.weight.float().cpu().numpy()
    up_matrix = model.model.layers[LAYER].mlp.up_proj.weight.float().cpu().numpy()
    model = None

    np.random.seed(42)
    random_matrix = np.random.randn(*gate_matrix.shape).astype(np.float32)

    print("Loading...")
    X, y = reload_activations_np(4, quick_for_testing=False)
    print("Done.")

    classes = ["code", "comments", "strings", "commented_code"]
    for i,clazz in enumerate(classes):
        print(f"ORIGINAL {clazz} n={np.sum(y==i)}")

    # balance = True

    # if balance:
    #     indices = []
    #     for i in range(4):
    #         indices.append(np.random.choice(np.where(y==i)[0], size=5000, replace=False))
    #     indices_subset = np.concatenate(indices)
    # else:
    #     indices_subset = np.random.choice(np.arange(X.shape[0]), size=20000, replace=False)
    indices_subset = np.where(np.logical_or(y == 0, y == 3))[0]    # only code and commented_code
    X = X[indices_subset]
    y = y[indices_subset]

    n_three = np.sum(y==3)
    indices_subset = np.concatenate([np.where(y==3)[0], np.random.choice(np.where(y==0)[0], size=n_three, replace=False)])
    X = X[indices_subset]
    y = y[indices_subset]
    for i,clazz in enumerate(classes):
        print(f"SUBSET {clazz} n={np.sum(y==i)}")

    y_random = np.random.permutation(y)

    aurocs_gate = []
    aurocs_gate2 = []
    aurocs_up = []
    aurocs_activated = []
    aurocs_random = []
    for test_ix in range(gate_matrix.shape[0]):
        if test_ix % 100 == 0:
            print(test_ix)
        gate = X @ gate_matrix[test_ix,:]
        auc = roc_auc_score(y==3, gate)
        aurocs_gate.append(max(auc, 1-auc))
        aurocs_gate2.append(auc)

        up = X @ up_matrix[test_ix,:]
        auc = abs_roc_auc_score(y==3, up)
        aurocs_up.append(auc)

        activated = torch.relu(torch.from_numpy(gate)).numpy()
        auc = abs_roc_auc_score(y==3, activated)
        aurocs_activated.append(auc)

        randmul = X @ random_matrix[test_ix,:]
        aurocs_random.append(abs_roc_auc_score(y==3, randmul))

    print("Gate AUROCs")
    for i in np.argsort(aurocs_gate)[::-1][:20]:
        print(f"{i:4d} {aurocs_gate2[i]:.4f}")

    fig, ax = plt.subplots(1,1, figsize=(6,4), squeeze=False)
    ax[0,0].plot(list(sorted(aurocs_gate, reverse=True))[:200], label="gate")
    ax[0,0].plot(list(sorted(aurocs_up, reverse=True))[:200], label="up")
    ax[0,0].plot(list(sorted(aurocs_activated, reverse=True))[:200], label="activated")
    ax[0,0].plot(list(sorted(aurocs_random, reverse=True))[:200], label="random")
    ax[0,0].legend()
    plt.tight_layout()
    plt.show()

if __name__ == "__main__":
    main()