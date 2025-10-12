import numpy as np
import matplotlib.pyplot as plt
from sklearn.decomposition import PCA
from sklearn.discriminant_analysis import LinearDiscriminantAnalysis
from sklearn.linear_model import LogisticRegression
from sklearn.svm import LinearSVC
import torch
import transformers

from code_reload import reload_activations_np

LAYER=13
DODGY_NEURON=1038   # very large neuron that messes things up

@torch.no_grad()
def main():
    model = transformers.AutoModelForCausalLM.from_pretrained(
        "google/gemma-3-1b-pt",
        device_map="auto",
        dtype="auto",
    )
    pre_ff_layernorm_weight = model.model.layers[LAYER].input_layernorm.weight.float().cpu().numpy()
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
    dodgy_size = np.array(X[:,DODGY_NEURON])
    n_code = len(keeps0)

    rsqrt = (np.mean(X ** 2, axis=-1, keepdims=True) + 1e-6) ** -0.5
    ff_inp = (X * rsqrt) * (1.0 + pre_ff_layernorm_weight.reshape(1,-1))

    X[:,DODGY_NEURON] /= 100

    # resid post attention
    svc = LinearSVC()
    svc.fit(X, y == 3)
    coef_norm = svc.coef_[0,:] / np.linalg.norm(svc.coef_[0,:])
    projections = coef_norm @ X.T

    remainder = X - projections.reshape(-1,1) * coef_norm.reshape(1,-1)
    pca = PCA(n_components=1)
    transformed = pca.fit_transform(remainder)[:,0]

    decision_function = svc.decision_function(X)
    c = (np.abs(decision_function) <= 1 + 1e-15)

    # ff input
    svc = LinearSVC()
    svc.fit(ff_inp, y == 3)
    coef_norm = svc.coef_[0,:] / np.linalg.norm(svc.coef_[0,:])
    projections2 = coef_norm @ ff_inp.T
    remainder = ff_inp - projections2.reshape(-1,1) * coef_norm.reshape(1,-1)
    pca = PCA(n_components=1)
    transformed2 = pca.fit_transform(remainder)[:,0]

    decision_function2 = svc.decision_function(ff_inp)
    c2 = (np.abs(decision_function2) <= 1 + 1e-15)
    s = 4

    fig, ax = plt.subplots(1, 2, figsize=(20,10))
    ax[0].set_ylabel("Projection Value")
    ax[0].set_xlabel("Remaining PCA Component")
    ax[0].hlines(0, color='gray', linestyle='dashed', alpha=0.5, xmin=-1000, xmax=1000)
    ax[0].scatter(transformed[:n_code], projections[:n_code], alpha=0.5, s=s, label="code", c=c[:n_code], cmap="autumn")
    ax[0].scatter(transformed[n_code:], projections[n_code:], alpha=0.5, s=s, label="commented_code", c=c[n_code:], cmap="winter")
    ax[0].legend()
    ax[0].set_title(f"Residual Stream Post Attention [scaled down neuron {DODGY_NEURON}]")
    ax[1].hlines(0, color='gray', linestyle='dashed', alpha=0.5, xmin=-20, xmax=20)
    ax[1].set_ylabel("Projection Value")
    ax[1].set_xlabel("Remaining PCA Component")
    ax[1].scatter(transformed2[:n_code], projections2[:n_code], alpha=0.5, s=s, c=c2[:n_code], label="code", cmap="autumn")
    ax[1].scatter(transformed2[n_code:], projections2[n_code:], alpha=0.5, s=s, c=c2[n_code:], label="commented_code", cmap="winter")
    ax[1].set_title("Feedforward Input")
    plt.tight_layout()
    plt.show()


if __name__ == "__main__":
    main()