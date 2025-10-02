import argparse
from nnsight import LanguageModel
import numpy as np
import torch
from matplotlib import pyplot as plt
from transformers import Gemma3Config, PretrainedConfig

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
        pos_embed = model.model.rotary_emb.output[0].save()
        pos_embed2 = model.model.rotary_emb.output[1].save()
    fig, ax = plt.subplots(1, 3, figsize=(10, 6), squeeze=False)
    ax[0,0].imshow(pos_embed[0,:,:].cpu(), aspect="auto")
    ax[0,1].imshow(pos_embed2[0,:,:].cpu(), aspect="auto")
    plt.tight_layout()
    plt.show()

if __name__ == "__main__":
    main()