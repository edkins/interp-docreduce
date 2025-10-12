import numpy as np
import matplotlib.pyplot as plt
from sklearn.decomposition import PCA
from sklearn.linear_model import LogisticRegression
import torch
import transformers

from code_reload import reload_activations_np

LAYER=13
NEURON=4205

@torch.no_grad()
def main():
    model = transformers.AutoModelForCausalLM.from_pretrained(
        "google/gemma-3-1b-pt",
        device_map="auto",
        dtype="auto",
    )
    gate_vector = model.model.layers[LAYER].mlp.gate_proj.weight[NEURON,:].float().cpu().numpy()

    print("Loading...")
    X, y = reload_activations_np(4, quick_for_testing=False)
    print("Done.")

    n_three = np.sum(y==3)
    keeps3 = np.where(y==3)[0]
    keeps0 = np.random.choice(np.where(y==0)[0], size=n_three, replace=False)
    keeps = np.concatenate([keeps3, keeps0])
    # lr_gate = LogisticRegression(penalty=None)
    # lr_gate.fit(X[keeps], y[keeps] == 3)

    coef = gate_vector

    coef_norm = coef / np.linalg.norm(coef)
    projections = coef_norm @ X[keeps].T

    remainder = X[keeps] - projections.reshape(-1,1) * coef_norm.reshape(1,-1)
    pca = PCA(n_components=5)
    transformed = pca.fit_transform(remainder)

    plt.figure()
    plt.xlabel("Projection Value")
    plt.ylabel("Remaining PCA Component")
    plt.scatter(projections[:len(keeps3)], transformed[:len(keeps3),0], alpha=0.1, label="code")
    plt.scatter(projections[len(keeps3):], transformed[len(keeps3):,0], alpha=0.1, label="commented_code")
    plt.legend()
    plt.show()


if __name__ == "__main__":
    main()