import argparse
import torch
from transformers import Gemma3ForCausalLM
from transformers.models.gemma3.modeling_gemma3 import Gemma3DecoderLayer
import transformers
from nnsight import LanguageModel

class PseudoLinearGemma3:
    tokens: torch.Tensor       # (n_tokens) int64

    embedding: torch.Tensor    # (vocab_size, d_model)
    embed_scale: torch.Tensor  # scalar

    position_embeddings_global_cos: torch.Tensor  # (n_tokens, d_head)
    position_embeddings_global_sin: torch.Tensor  # (n_tokens, d_head)
    position_embeddings_local_cos: torch.Tensor   # (n_tokens, d_head)
    position_embeddings_local_sin: torch.Tensor   # (n_tokens, d_head)

    wq: torch.Tensor        # (n_layers, n_heads, d_model, d_head)
    wk: torch.Tensor        # (n_layers, n_kv, d_model, d_head)

    resid: torch.Tensor        # (n_layers, n_tokens, d_model)
    input_layernorm_weight: torch.Tensor  # (n_layers, d_model)
    input_layernorm_rsqrt: torch.Tensor   # (n_layers, d_model)
    q_states: torch.Tensor  # (n_layers, n_heads, n_tokens, d_head)
    k_states: torch.Tensor  # (n_layers, n_kv, n_tokens, d_head)

    temp: torch.Tensor  # for debugging only

    def __init__(self, gemma: Gemma3ForCausalLM, tokens: torch.Tensor):
        assert len(tokens.shape) == 1, f"Expected 1D tensor, got {tokens.shape}"
        assert tokens.dtype == torch.int64, f"Expected int64 tensor, got {tokens.dtype}"
        self.tokens = tokens
        self.embedding = gemma.model.embed_tokens.weight
        self.embed_scale = getattr(gemma.model.embed_tokens, "embed_scale").float().cpu()

        self.resid = torch.zeros((self.n_layers, self.n_tokens, self.d_model))
        self.input_layernorm_weight = torch.zeros((self.n_layers, self.d_model))
        self.input_layernorm_rsqrt = torch.zeros((self.n_layers, self.n_tokens, self.d_model))
        self.wq = torch.zeros((self.n_layers, self.n_heads, self.d_model, self.d_head))
        self.wk = torch.zeros((self.n_layers, self.n_kv, self.d_model, self.d_head))
        self.q_states = torch.zeros((self.n_layers, self.n_heads, self.n_tokens, self.d_head))
        self.k_states = torch.zeros((self.n_layers, self.n_kv, self.n_tokens, self.d_head))

        resid = self.embedding[tokens] * self.embed_scale
        self.resid[0] = resid

        global_cos, global_sin = gemma.model.rotary_emb(resid.unsqueeze(0), torch.arange(self.n_tokens, device=tokens.device).unsqueeze(0))
        global_cos = global_cos[0]
        global_sin = global_sin[0]
        self.position_embeddings_global_cos = global_cos.cpu()
        self.position_embeddings_global_sin = global_sin.cpu()
        local_cos, local_sin = gemma.model.rotary_emb_local(resid.unsqueeze(0), torch.arange(self.n_tokens, device=tokens.device).unsqueeze(0))
        local_cos = local_cos[0]
        local_sin = local_sin[0]
        self.position_embeddings_local_cos = local_cos.cpu()
        self.position_embeddings_local_sin = local_sin.cpu()

        for layer_idx, layer in enumerate(gemma.model.layers):
            assert isinstance(layer, Gemma3DecoderLayer)
            self.input_layernorm_weight[layer_idx] = layer.input_layernorm.weight

            resid = resid.float()
            rsqrt = torch.rsqrt(resid.pow(2).mean(-1, keepdim=True) + self.rms_norm_eps)
            self.input_layernorm_rsqrt[layer_idx] = rsqrt

            resid = (resid * rsqrt) * (1.0 + layer.input_layernorm.weight.float())
            resid = resid.to(torch.bfloat16)

            is_sliding = self.full_attention[layer_idx] == 0

            wq = layer.self_attn.q_proj.weight.reshape(self.n_heads, self.d_head, self.d_model).permute(0, 2, 1)
            wk = layer.self_attn.k_proj.weight.reshape(self.n_kv, self.d_head, self.d_model).permute(0, 2, 1)
            self.wq[layer_idx] = wq.float().cpu()
            self.wk[layer_idx] = wk.float().cpu()

            q_states = torch.einsum("td,hdm->htm", resid, wq)
            k_states = torch.einsum("td,kdm->ktm", resid, wk)

            self.q_states[layer_idx] = q_states
            self.k_states[layer_idx] = k_states

            self.temp = k_states
            break

    @property
    def n_tokens(self) -> int:
        return self.tokens.shape[0]
    
    @property
    def vocab_size(self) -> int:
        return 262144

    @property
    def d_model(self) -> int:
        return 1152
    
    @property
    def d_head(self) -> int:
        return 256
    
    @property
    def n_layers(self) -> int:
        return 26
    
    @property
    def n_heads(self) -> int:
        return 4
    
    @property
    def n_kv(self) -> int:
        return 1
    
    @property
    def rms_norm_eps(self) -> float:
        return 1e-6
    
    @property
    def full_attention(self) -> list[int]:
        return [0, 0, 0, 0, 0, 1, 0, 0, 0, 0, 0, 1, 0, 0, 0, 0, 0, 1, 0, 0, 0, 0, 0, 1, 0, 0]

def rotate_half(x):
    assert len(x.shape) == 2
    """Rotates half the hidden dims of the input."""
    x1 = x[:, : x.shape[-1] // 2]
    x2 = x[:, x.shape[-1] // 2 :]
    return torch.cat((-x2, x1), dim=-1)

def print_comparison(tokens, for_comparison=None):
    model = LanguageModel("google/gemma-3-1b-pt", device_map="auto", dtype="bfloat16")
    setattr(model.config, "_attn_implementation", "eager")
    with model.trace(tokens):
        value = model.model.layers[0].self_attn.k_proj.output.save()
    value = value.reshape(5, 1, 256).permute(1, 0, 2)
    print(value)
    if for_comparison is not None:
        print(value.shape, for_comparison.shape)
        print(for_comparison.to(value.device) / value)

@torch.no_grad()
def main():
    parser = argparse.ArgumentParser(description="Process some documents.")
    parser.add_argument("input_file", type=str, help="Path to the input file")
    args = parser.parse_args()
    with open(args.input_file, "r") as file:
        document_text = file.read()
    model = transformers.AutoModelForCausalLM.from_pretrained(
        "google/gemma-3-1b-pt",
        device_map="auto",
        dtype="auto",
    )
    model.config._attn_implementation = "eager"
    tokenizer = transformers.AutoTokenizer.from_pretrained(
        "google/gemma-3-1b-pt",
    )
    assert isinstance(model, Gemma3ForCausalLM)

    tokens = tokenizer(document_text, return_tensors="pt").input_ids[0,:].to(model.device)
    pseudo = PseudoLinearGemma3(model, tokens)

    comparison = model(input_ids=tokens.unsqueeze(0), output_hidden_states=True, output_attentions=True)
    # print(pseudo.input_layernorm_rsqrt[0])
    # print(comparison.hidden_states[0][0])
    # print(pseudo.resid[0])

    # print(comparison.attentions[0][0])
    print_comparison(tokens, for_comparison=pseudo.temp)


if __name__ == "__main__":
    main()