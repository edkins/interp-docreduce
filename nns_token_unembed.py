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
        token_embeds.append(model.model.layers[n_layers-1].output[0].save())
        token_embeds.append(model.model.norm.input.save())
        token_embeds.append(model.model.norm.output.save())
        token_embeds.append(model.lm_head.input.save())
    token_embed = torch.stack(token_embeds).squeeze(1)
    print(token_embed.shape)
    fig, ax = plt.subplots(6, 1, figsize=(10, 6), squeeze=False)
    for i in range(5):
        j = n_layers - 1 + i
        maximum = token_embed[j,:,:].abs().max()
        ax[i,0].imshow(token_embed[j,:,:].cpu(), aspect="auto", interpolation="nearest", cmap="coolwarm", vmin=-maximum/2, vmax=maximum/2)

    max_slot = token_embed[n_layers-1,:,:].abs().sum(dim=0).argmax().item()
    print("max slot", max_slot)
    unembed = model.lm_head.weight

    rmsw = model.model.norm.weight.unsqueeze(0)
    print("rmsw", rmsw.shape)

    # ax[5,0].imshow(unembed[:1000,:].cpu(), aspect="auto", interpolation="nearest")
    # ax[5,0].plot(torch.clamp(1/(1-rmsw),min=0).cpu())
    stuff = (token_embed[-1,:,:] * (1 + rmsw)).cpu()
    maximum = stuff.abs().max()
    ax[5,0].imshow(stuff, aspect="auto", interpolation="nearest", cmap="coolwarm", vmin=-maximum/2, vmax=maximum/2)

    plt.tight_layout()
    plt.show()

if __name__ == "__main__":
    main()