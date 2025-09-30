import argparse
from sklearn.decomposition import PCA
import transformers
import torch
import numpy as np
import matplotlib.pyplot as plt

@torch.no_grad()
def main():
    # matplotlib.use("qtagg")
    parser = argparse.ArgumentParser(description="Process some documents.")
    parser.add_argument("input_file", type=str, help="Path to the input file")
    parser.add_argument("--pca", action="store_true", help="Use PCA to compute colors")
    parser.add_argument("--rainbow", action="store_true", help="Use arbitrary rainbow colors")
    args = parser.parse_args()

    model = transformers.AutoModelForCausalLM.from_pretrained(
        "google/gemma-3-1b-pt",
        device_map="auto",
        dtype="auto"
    )
    tokenizer = transformers.AutoTokenizer.from_pretrained(
        "google/gemma-3-1b-pt",
    )
    
    with open(args.input_file, 'r') as file:
        document = file.read()

    d_model = 1152
    max_n_tokens = 2000
    n_layers = 27

    document_tokens = torch.tensor([tokenizer(document)[0].ids[:max_n_tokens]], dtype=torch.int32, device=model.device)
    n_tokens = document_tokens.shape[1]
    stuff = model(input_ids=document_tokens, use_cache=False, output_hidden_states=True).hidden_states
    assert len(stuff) == n_layers, f"Unexpected number of layers: {len(stuff)}"

    model = None
    
    rainbow = np.zeros((d_model, 3), dtype=np.float32)
    for i in range(d_model):
        rainbow[i,0] = (i % 6 == 0) - (i % 6 == 3)
        rainbow[i,1] = (i % 6 == 1) - (i % 6 == 4)
        rainbow[i,2] = (i % 6 == 2) - (i % 6 == 5)

    if args.pca or args.rainbow:
        X = np.zeros((n_layers - 1, n_tokens, 3), dtype=np.float32)
    else:
        X = np.zeros((n_layers - 1, n_tokens), dtype=np.float32)

    if args.pca:
        pca = PCA(n_components=3)
        pca.fit(stuff[n_layers//2][0].to(torch.float32).cpu().numpy())
    else:
        pca = None

    for layer in range(n_layers - 1):
        item0 = stuff[layer][0]
        item1 = stuff[layer + 1][0]
        distance = torch.norm(item1 - item0, dim=-1)
        if args.rainbow:
            # color = np.dot((item1 - item0)[0].to(torch.float32).cpu().numpy(), rainbow)
            # color = (item1 - item0)[0,:,:3].to(torch.float32).cpu().numpy()
            v = (item1 - item0).to(torch.float32).cpu().numpy()
            color = np.stack((v[:,:d_model//3].sum(axis=1), v[:,d_model//3:2*d_model//3].sum(axis=1), v[:,2*d_model//3:].sum(axis=1)), axis=1)
            X[layer, :, :] = np.clip(0.5 + 0.001 * color, 0, 1)
        elif args.pca:
            assert pca is not None
            color = pca.transform((item1 - item0).to(torch.float32).cpu().numpy())
            # cmin = color.min(axis=0)
            # cmax = color.max(axis=0)
            X[layer, :, :] = color
        else:
            X[layer, :] = distance.to(torch.float32).cpu().numpy()
        if layer == 6:
            greatest = torch.topk(distance, 20)
            print(greatest)
            for i, tpos in enumerate(greatest.indices):
                before = tokenizer.decode(document_tokens[0, max(0, tpos-5):tpos])
                token = tokenizer.decode(document_tokens[0, tpos:tpos+1])
                after = tokenizer.decode(document_tokens[0, tpos+1:tpos+6])
                print(f"Layer {layer} token {tpos} change {greatest.values[i].item()}: '{before}\33[7m{token}\33[m{after}'")

    if args.pca:
        mean = X.mean(axis=(0,1), keepdims=True)
        mult = [[[0.0001, 0.001, 0.001]]]
        X = np.clip((X - mean) * mult + 0.5, 0, 1)
        X = X[:,:,[1,0,2]]  # swap red and green to get green-red-blue. This highlights first principal component in green

    fig, ax = plt.subplots(1, 1, figsize=(10, 6), squeeze=False)
    ax[0, 0].imshow(np.log1p(X), aspect='auto', cmap='viridis')
    ax[0, 0].set_xlabel("Token position")
    ax[0, 0].set_ylabel("Layer")
    ax[0, 0].set_title("Change in representation per layer")
    ax[0, 0].set_yticks(np.arange(n_layers - 1))
    ax[0, 0].set_yticklabels([str(i) for i in range(n_layers - 1)])
    plt.tight_layout()
    plt.show()

if __name__ == "__main__":
    main()
