import numpy as np
import matplotlib.pyplot as plt
from sklearn.decomposition import PCA
from sklearn.linear_model import LogisticRegression
import torch
import transformers

from code_reload import reload_activations_np

LAYER=13
GATE1=4205
GATE2=2247

@torch.no_grad()
def main():
    model = transformers.AutoModelForCausalLM.from_pretrained(
        "google/gemma-3-1b-pt",
        device_map="auto",
        dtype="auto",
    )
    pre_ff_layernorm_weight = model.model.layers[LAYER].input_layernorm.weight.float().cpu().numpy()
    gate_vector1 = model.model.layers[LAYER].mlp.gate_proj.weight[GATE1,:].float().cpu().numpy()
    gate_vector2 = model.model.layers[LAYER].mlp.gate_proj.weight[GATE2,:].float().cpu().numpy()
    print(gate_vector1.shape, gate_vector2.shape)
    model = None

    print("Loading...")
    X, y = reload_activations_np(4, quick_for_testing=False, place="residpa")
    print("Done.")

    n_three = np.sum(y==3)
    keeps3 = np.where(y==3)[0]
    keeps0 = np.random.choice(np.where(y==0)[0], size=n_three, replace=False)
    keeps = np.concatenate([keeps0, keeps3])

    X = X[keeps]
    y = y[keeps]
    n_code = len(keeps0)

    rsqrt = (np.mean(X ** 2, axis=-1, keepdims=True) + 1e-6) ** -0.5
    ff_inp = (X * rsqrt) * (1.0 + pre_ff_layernorm_weight.reshape(1,-1))

    # ff input
    x = ff_inp @ gate_vector1
    y = ff_inp @ gate_vector2

    s = 4

    fig, ax = plt.subplots(1, 1, figsize=(20,10), squeeze=False)
    ax[0,0].set_xlabel(f"Neuron {GATE1} Activation")
    ax[0,0].set_ylabel(f"Neuron {GATE2} Activation")
    ax[0,0].scatter(x[:n_code], y[:n_code], alpha=0.5, s=s, label="code")
    ax[0,0].scatter(x[n_code:], y[n_code:], alpha=0.5, s=s, label="commented_code")
    ax[0,0].legend()
    plt.tight_layout()
    plt.show()


if __name__ == "__main__":
    main()