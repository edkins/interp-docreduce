import argparse
from nnsight import LanguageModel
import numpy as np
import torch
from matplotlib import pyplot as plt
from transformers import Gemma3Config, PretrainedConfig
from sklearn.decomposition import PCA

@torch.no_grad()
def main():
    parser = argparse.ArgumentParser(description="Process some documents.")
    parser.add_argument("input_file", type=str, help="Path to the input file")
    args = parser.parse_args()

    with open(args.input_file, "r") as file:
        document = file.read()

    model = LanguageModel("google/gemma-3-1b-pt", device_map="auto")
    model.config._attn_implementation = "eager"
    tokens = model.tokenizer(document, return_tensors="pt")["input_ids"][:,:500]  # type: ignore
    n_tokens = tokens.shape[1]
    n_layers = 26
    d_model = model.model.config.hidden_size
    n_heads = 4
    with model.trace(tokens, output_attentions=True):
        token_embed = model.model.embed_tokens.output.save()
    fig, ax = plt.subplots(3, 1, figsize=(10, 6), squeeze=False)
    ax[0,0].imshow(token_embed[0,:,:].cpu(), aspect="auto", interpolation="nearest")

    pca = PCA(n_components=min(n_tokens, d_model))

    X2 = pca.fit_transform(token_embed[0,:,:].cpu())[:,:16]
    X1 = pca.components_[:16,:]
    print(X1.shape, X2.shape)
    ax[1,0].imshow(X1, aspect="auto", interpolation="nearest")
    ax[2,0].imshow(X2, aspect="auto", interpolation="nearest")

    plt.tight_layout()
    plt.show()

if __name__ == "__main__":
    main()