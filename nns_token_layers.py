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
    token_embeds = []
    with model.trace(tokens, output_attentions=True):
        for layer in range(n_layers):
            token_embeds.append(model.model.layers[layer].input.save())
    token_embed = torch.stack(token_embeds).squeeze(1)
    print(token_embed.shape)
    fig, ax = plt.subplots(n_layers, 1, figsize=(10, 6), squeeze=False)
    for i in range(n_layers):
        maximum = token_embed[i,:,:].abs().max()
        ax[i,0].imshow(token_embed[i,:,:].cpu(), aspect="auto", interpolation="nearest", cmap="coolwarm", vmin=-maximum/2, vmax=maximum/2)
    plt.tight_layout()
    plt.show()

if __name__ == "__main__":
    main()