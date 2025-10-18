from dataclasses import dataclass
import re
from typing import Callable, Literal
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer, Gemma3ForCausalLM
from transformers.models.gemma3.modeling_gemma3 import Gemma3DecoderLayer

# N_TOKENS=643619
VOCAB_SIZE=262144
D_MODEL=1152
D_HEAD=256
N_LAYERS=26
N_HEADS_PER_KV=4
N_KV=1
RMS_NORM_EPS=1e-6
FULL_ATTN=(0, 0, 0, 0, 0, 1, 0, 0, 0, 0, 0, 1, 0, 0, 0, 0, 0, 1, 0, 0, 0, 0, 0, 1, 0, 0)
SLIDING_WINDOW=512
ATTN_SCALING=0.0625
INTERMEDIATE_SIZE=6912

Status=Literal["full","partial","break"]

@dataclass
class Node:
    name: str
    parents: tuple[str, ...]
    shape: tuple[str, ...]
    calc: Callable[[tuple[torch.Tensor, ...]], torch.Tensor] | None   # none for global inputs
    full_calc: bool = False
    dtype: torch.dtype = torch.bfloat16

def layernorm(inp: torch.Tensor, layernorm_weight: torch.Tensor):
    inpf = inp.float()
    rsqrt = torch.rsqrt(inpf.pow(2).mean(-1, keepdim=True) + RMS_NORM_EPS)
    inpf = (inpf * rsqrt) * (1.0 + layernorm_weight.float())
    return inpf.to(torch.bfloat16)

def rotate_half(x):
    """Rotates half the hidden dims of the input."""
    x1 = x[..., : x.shape[-1] // 2]
    x2 = x[..., x.shape[-1] // 2 :]
    return torch.cat((-x2, x1), dim=-1)

def full_graph() -> list[Node]:
    result = [
        Node(name="w_embedding", parents=(), calc=None, shape=("vocab_size", "d_model")),
        Node(name="w_embed_scale", parents=(), calc=None, shape=()),

        Node(name="tokens", parents=(), calc=None, shape=("n_tokens",), dtype=torch.int64),
        Node(
            name="resid0",
            parents=("tokens","w_embedding","w_embed_scale"),
            shape=("n_tokens", "d_model"),
            calc=lambda inp: (inp[1][inp[0]] * inp[2])
        ),

        Node(name="local_cos", parents=(), calc=None, shape=("n_tokens", "d_head")),
        Node(name="local_sin", parents=(), calc=None, shape=("n_tokens", "d_head")),
        Node(name="local_attn_mask", parents=(), calc=None, shape=("n_tokens", "n_tokens")),
        Node(name="global_cos", parents=(), calc=None, shape=("n_tokens", "d_head")),
        Node(name="global_sin", parents=(), calc=None, shape=("n_tokens", "d_head")),
        Node(name="global_attn_mask", parents=(), calc=None, shape=("n_tokens", "n_tokens")),
    ]
    for i, full_attn in enumerate(FULL_ATTN):
        locality = "global" if full_attn == 1 else "local"

        result.extend([
            # weights
            Node(name=f"w_input_layernorm{i}", parents=(), calc=None, shape=("d_model",)),
            Node(name=f"w_qnorm{i}", parents=(), calc=None, shape=("d_head",)),
            Node(name=f"w_knorm{i}", parents=(), calc=None, shape=("d_head",)),
            Node(name=f"wq{i}", parents=(), calc=None, shape=("n_kv", "n_heads_per_kv", "d_model", "d_head")),
            Node(name=f"wk{i}", parents=(), calc=None, shape=("n_kv", "d_model", "d_head")),
            Node(name=f"wv{i}", parents=(), calc=None, shape=("n_kv", "d_model", "d_head")),
            Node(name=f"wo{i}", parents=(), calc=None, shape=("n_kv", "n_heads_per_kv", "d_head", "d_model")),
            Node(name=f"pa_layernorm{i}", parents=(), calc=None, shape=("d_model",)),
            Node(name=f"w_pre_ff_layernorm{i}", parents=(), calc=None, shape=("d_model",)),
            Node(name=f"w_gate{i}", parents=(), calc=None, shape=("d_model", "intermediate_size")),
            Node(name=f"w_up{i}", parents=(), calc=None, shape=("d_model", "intermediate_size")),
            Node(name=f"w_down{i}", parents=(), calc=None, shape=("intermediate_size", "d_model")),
            Node(name=f"w_post_ff_layernorm{i}", parents=(), calc=None, shape=("d_model",)),

            # pre-attention
            Node(name=f"attn_in{i}", parents=(f"resid{i}", f"w_input_layernorm{i}"), shape=("n_tokens", "d_model"), calc=lambda inp: layernorm(inp[0], inp[1])),
            Node(name=f"q_proj{i}", parents=(f"attn_in{i}",f"wq{i}"), shape=("n_kv", "n_heads_per_kv", "n_tokens", "d_head"), calc=lambda inp: torch.einsum("td,hpdm->hptm", inp[0], inp[1])),
            Node(name=f"k_proj{i}", parents=(f"attn_in{i}",f"wk{i}"), shape=("n_kv", "n_tokens", "d_head"), calc=lambda inp: torch.einsum("td,kdm->ktm", inp[0], inp[1])),
            Node(name=f"v_proj{i}", parents=(f"attn_in{i}",f"wv{i}"), shape=("n_kv", "n_tokens", "d_head"), calc=lambda inp: torch.einsum("td,vdm->vtm", inp[0], inp[1])),
            Node(name=f"q_norm{i}", parents=(f"q_proj{i}", f"w_qnorm{i}"), shape=("n_kv", "n_heads_per_kv", "n_tokens", "d_head"), calc=lambda inp: layernorm(inp[0], inp[1])),
            Node(name=f"k_norm{i}", parents=(f"k_proj{i}", f"w_knorm{i}"), shape=("n_kv", "n_tokens", "d_head"), calc=lambda inp: layernorm(inp[0], inp[1])),
            Node(
                name=f"q_rotated{i}",
                parents=(f"q_norm{i}", f"{locality}_cos", f"{locality}_sin"),
                shape=("n_kv", "n_heads_per_kv", "n_tokens", "d_head"),
                calc=lambda inp: (inp[0] * inp[1]) + (rotate_half(inp[0]) * inp[2])),
            Node(
                name=f"k_rotated{i}",
                parents=(f"k_norm{i}", f"{locality}_cos", f"{locality}_sin"),
                shape=("n_kv", "n_tokens", "d_head"),
                calc=lambda inp: (inp[0] * inp[1]) + (rotate_half(inp[0]) * inp[2])),
            # attention
            Node(
                name=f"attn_weights{i}",
                parents=(f"q_rotated{i}", f"k_rotated{i}", f"{locality}_attn_mask"),
                shape=("n_kv", "n_heads_per_kv", "n_tokens", "n_tokens"),
                calc=lambda inp: torch.softmax(torch.einsum("hpqd,hkd->hpqk", inp[0], inp[1]) * ATTN_SCALING + inp[2], dim=-1, dtype=torch.float32).to(torch.bfloat16),
                full_calc=True,
            ),
            Node(
                name=f"attn_v{i}",
                parents=(f"attn_weights{i}", f"v_proj{i}"),
                shape=("n_kv", "n_heads_per_kv", "n_tokens", "d_head"),
                calc=lambda inp: torch.einsum("Hqk,Hkd->Hqd", inp[0].reshape(N_KV * N_HEADS_PER_KV, inp[0].shape[-2], inp[0].shape[-1]), inp[1].repeat_interleave(N_HEADS_PER_KV, dim=0)).reshape(N_KV, N_HEADS_PER_KV, inp[1].shape[-2], D_HEAD),
                full_calc=True,
            ),
            Node(
                name=f"attn_out{i}",
                parents=(f"attn_v{i}", f"wo{i}"),
                shape=("n_tokens", "d_model"),
                calc=lambda inp: torch.einsum("Hqd,Hdm->qm", inp[0].reshape(N_KV * N_HEADS_PER_KV, inp[0].shape[-2], D_HEAD), inp[1].reshape(N_KV * N_HEADS_PER_KV, D_HEAD, D_MODEL)),
            ),
            # post-attention
            Node(
                name=f"attn_norm{i}",
                parents=(f"attn_out{i}", f"pa_layernorm{i}"),
                shape=("n_tokens", "d_model"),
                calc=lambda inp: layernorm(inp[0], inp[1]),
            ),
            Node(name=f"resid_pa{i}", parents=(f"resid{i}", f"attn_norm{i}"), shape=("n_tokens", "d_model"), calc=lambda inp: inp[0] + inp[1]),
            # feedforward
            Node(name=f"ff_in{i}", parents=(f"resid_pa{i}", f"w_pre_ff_layernorm{i}"), shape=("n_tokens", "d_model"), calc=lambda inp: layernorm(inp[0], inp[1])),
            Node(name=f"gate{i}", parents=(f"ff_in{i}", f"w_gate{i}"), shape=("n_tokens", "intermediate_size"), calc=lambda inp: torch.matmul(inp[0], inp[1])),
            Node(name=f"up{i}", parents=(f"ff_in{i}", f"w_up{i}"), shape=("n_tokens", "intermediate_size"), calc=lambda inp: torch.matmul(inp[0], inp[1])),
            Node(name=f"activated{i}", parents=(f"gate{i}", f"up{i}"), shape=("n_tokens", "intermediate_size"), calc=lambda inp: torch.nn.functional.gelu(inp[0], approximate="tanh") * inp[1]),
            Node(name=f"down{i}", parents=(f"activated{i}", f"w_down{i}"), shape=("n_tokens", "d_model"), calc=lambda inp: torch.matmul(inp[0], inp[1])),
            Node(name=f"ff_out{i}", parents=(f"down{i}", f"w_post_ff_layernorm{i}"), shape=("n_tokens", "d_model"), calc=lambda inp: layernorm(inp[0], inp[1])),
            Node(name=f"resid{i+1}", parents=(f"resid_pa{i}", f"ff_out{i}"), shape=("n_tokens", "d_model"), calc=lambda inp: inp[0] + inp[1]),
        ])
    return result

# @dataclass
# class Ask:
#     resid: list[int] | None = None
#     attn_in: list[int] | None = None
#     q: list[int] | None = None
#     k: list[int] | None = None
#     v: list[int] | None = None
#     attn: list[int] | None = None
#     attn_out: list[int] | None = None
#     resid_pa: list[int] | None = None
#     ff_in: list[int] | None = None
#     gate: list[int] | None = None
#     up: list[int] | None = None
#     activated: list[int] | None = None
#     down: list[int] | None = None
#     ff_out: list[int] | None = None

#     def need(self, layer: int, pos: int, status: Status) -> tuple[bool, Status]:
#         pass

#     def has(self, layer: int, pos: int) -> bool:
#         return any(
#             i >= pos and pos_list is not None and layer in pos_list
#             for i, pos_list in enumerate([
#                 self.resid,
#                 self.attn_in,
#                 self.q,
#                 self.k,
#                 self.v,
#                 self.attn,
#                 self.attn_out,
#                 self.resid_pa,
#                 self.ff_in,
#                 self.gate,
#                 self.up,
#                 self.activated,
#                 self.down,
#                 self.ff_out,
#             ])
#         )

# @dataclass
# class Answer:
#     resid: torch.Tensor
#     attn_in: torch.Tensor
#     q: torch.Tensor
#     k: torch.Tensor
#     v: torch.Tensor
#     attn: torch.Tensor
#     attn_out: torch.Tensor
#     resid_pa: torch.Tensor
#     ff_in: torch.Tensor
#     gate: torch.Tensor
#     up: torch.Tensor
#     activated: torch.Tensor
#     down: torch.Tensor
#     ff_out: torch.Tensor

# def _layer_forward(
#         resid: torch.Tensor,
#         layer: int,
#         gemma_layer: Gemma3DecoderLayer,
#         doc_starts: torch.Tensor,
#         ask: Ask,
#         answer: Answer,
# ) -> torch.Tensor:
#     self.input_layernorm_weight[layer_idx,:] = layer.input_layernorm.weight
#     attn_inp = resid.float()
#     rsqrt = torch.rsqrt(attn_inp.pow(2).mean(-1, keepdim=False) + self.rms_norm_eps)
#     self.input_layernorm_rsqrt[layer_idx,:] = rsqrt
#     attn_inp = (attn_inp * rsqrt.unsqueeze(-1)) * (1.0 + layer.input_layernorm.weight.float())
#     attn_inp = attn_inp.to(torch.bfloat16)

#     is_sliding = self.full_attention[layer_idx] == 0

#     # q_proj, k_proj and v_proj
#     wq = layer.self_attn.q_proj.weight.reshape(self.n_kv, self.n_heads_per_kv, self.d_head, self.d_model).permute(0, 1, 3, 2)
#     wk = layer.self_attn.k_proj.weight.reshape(self.n_kv, self.d_head, self.d_model).permute(0, 2, 1)
#     wv = layer.self_attn.v_proj.weight.reshape(self.n_kv, self.d_head, self.d_model).permute(0, 2, 1)
#     wo = layer.self_attn.o_proj.weight.reshape(self.d_model, self.n_kv, self.n_heads_per_kv, self.d_head).permute(1, 2, 3, 0)
#     self.wq[layer_idx,:,:,:,:] = wq.float().cpu()
#     self.wk[layer_idx,:,:,:] = wk.float().cpu()
#     self.wv[layer_idx,:,:,:] = wv.float().cpu()
#     self.wo[layer_idx,:,:,:,:] = wo.float().cpu()

#     q_states = torch.einsum("td,hpdm->hptm", attn_inp, wq)
#     k_states = torch.einsum("td,kdm->ktm", attn_inp, wk)
#     v_states = torch.einsum("td,vdm->vtm", attn_inp, wv)

#     self.q_proj[layer_idx,:,:,:] = q_states
#     self.k_proj[layer_idx,:,:,:] = k_states
#     self.v_proj[layer_idx,:,:,:] = v_states

#     # q_norm and k_norm (no v_norm)
#     self.qnorm_weight[layer_idx] = layer.self_attn.q_norm.weight
#     self.knorm_weight[layer_idx] = layer.self_attn.k_norm.weight
#     q_states = q_states.float()
#     k_states = k_states.float()
#     qnorm_rsqrt = torch.rsqrt(q_states.pow(2).mean(-1, keepdim=False) + self.rms_norm_eps)
#     knorm_rsqrt = torch.rsqrt(k_states.pow(2).mean(-1, keepdim=False) + self.rms_norm_eps)
#     self.qnorm_rsqrt[layer_idx] = qnorm_rsqrt
#     self.knorm_rsqrt[layer_idx] = knorm_rsqrt
#     q_states = (q_states * qnorm_rsqrt.unsqueeze(-1)) * (1.0 + layer.self_attn.q_norm.weight.float())
#     k_states = (k_states * knorm_rsqrt.unsqueeze(-1)) * (1.0 + layer.self_attn.k_norm.weight.float())
#     q_states = q_states.to(torch.bfloat16)
#     k_states = k_states.to(torch.bfloat16)

#     # apply rotary embeddings to k and q
#     if is_sliding:
#         q_states = (q_states * local_cos) + (rotate_half(q_states) * local_sin)
#         k_states = (k_states * local_cos) + (rotate_half(k_states) * local_sin)
#         attention_mask = sliding_attn_mask
#     else:
#         q_states = (q_states * global_cos) + (rotate_half(q_states) * global_sin)
#         k_states = (k_states * global_cos) + (rotate_half(k_states) * global_sin)
#         attention_mask = full_attn_mask

#     # attention weights
#     attn_weights = torch.einsum("hpqd,hkd->hpqk", q_states, k_states) * self.attn_scaling + attention_mask
#     attn_weights = torch.softmax(attn_weights, dim=-1, dtype=torch.float32).to(torch.bfloat16)
#     self.attn_weights[layer_idx,:,:,:,:] = attn_weights
    
#     # attention output
#     # attn_output = torch.einsum("hpqk,hkd->hpqd", attn_weights, v_states)  # what we meant to do
#     attn_output = torch.einsum("Hqk,Hkd->Hqd", attn_weights.reshape(self.n_kv * self.n_heads_per_kv, self.n_tokens, self.n_tokens), v_states.repeat_interleave(self.n_heads_per_kv, dim=0)).reshape(self.n_kv, self.n_heads_per_kv, self.n_tokens, self.d_head)  # numerically closer to what huggingface uses

#     # attn_output, attn_weights2 = eager_attention_forward(
#     #     module = layer.self_attn,
#     #     query = q_states.unsqueeze(0),
#     #     key = k_states.unsqueeze(0),
#     #     value = torch.zeros((1, self.n_kv, self.n_tokens, self.d_head), device=q_states.device, dtype=q_states.dtype),
#     #     attention_mask = attention_mask.unsqueeze(0).unsqueeze(0),
#     # )

#     # self.temp = attn_output.permute(0,2,1,3).reshape(self.n_kv, self.n_tokens, self.d_head * self.n_heads_per_kv)

#     # attn_output = torch.einsum("hpqd,hpdm->qm")
#     attn_output = torch.einsum("Hqd,Hdm->qm", attn_output.reshape(self.n_kv * self.n_heads_per_kv, self.n_tokens, self.d_head), wo.reshape(self.n_kv * self.n_heads_per_kv, self.d_head, self.d_model))
#     # self.temp = v_states
#     # self.temp = attn_weights


#     # post-attention layernorm
#     self.post_attn_layernorm_weight[layer_idx,:] = layer.post_attention_layernorm.weight
#     attn_output = attn_output.float()
#     rsqrt = torch.rsqrt(attn_output.pow(2).mean(-1, keepdim=False) + self.rms_norm_eps)
#     self.post_attn_layernorm_rsqrt[layer_idx] = rsqrt
#     attn_output = (attn_output * rsqrt.unsqueeze(-1)) * (1.0 + layer.post_attention_layernorm.weight.float())
#     attn_output = attn_output.to(torch.bfloat16)

#     # add attention output back into residual stream
#     resid = resid + attn_output
#     self.post_attn_resid[layer_idx,:,:] = resid

#     # pre-feedforward layernorm
#     self.pre_ff_layernorm_weight[layer_idx,:] = layer.pre_feedforward_layernorm.weight
#     ff_inp = resid.float()
#     rsqrt = torch.rsqrt(ff_inp.pow(2).mean(-1, keepdim=False) + self.rms_norm_eps)
#     self.pre_ff_layernorm_rsqrt[layer_idx] = rsqrt
#     ff_inp = (ff_inp * rsqrt.unsqueeze(-1)) * (1.0 + layer.pre_feedforward_layernorm.weight.float())
#     ff_inp = ff_inp.to(torch.bfloat16)
#     self.mlp_inp[layer_idx,:,:] = ff_inp

#     # mlp
#     self.gate_weight[layer_idx,:,:] = layer.mlp.gate_proj.weight.T
#     self.up_weight[layer_idx,:,:] = layer.mlp.up_proj.weight.T
#     self.down_weight[layer_idx,:,:] = layer.mlp.down_proj.weight.T
#     gate = torch.matmul(ff_inp, layer.mlp.gate_proj.weight.T)
#     self.gate[layer_idx,:,:] = gate
#     up = torch.matmul(ff_inp, layer.mlp.up_proj.weight.T)
#     activated = torch.nn.functional.gelu(gate, approximate="tanh") * up
#     down = torch.matmul(activated, layer.mlp.down_proj.weight.T)
#     self.activated[layer_idx,:,:] = activated
#     self.down[layer_idx,:,:] = down
#     self.up[layer_idx,:,:] = up

#     # post-feedforward layernorm
#     self.post_ff_layernorm_weight[layer_idx,:] = layer.post_feedforward_layernorm.weight
#     down = down.float()
#     rsqrt = torch.rsqrt(down.pow(2).mean(-1, keepdim=False) + self.rms_norm_eps)
#     self.post_ff_layernorm_rsqrt[layer_idx,:] = rsqrt
#     down = (down * rsqrt.unsqueeze(-1)) * (1.0 + layer.post_feedforward_layernorm.weight.float())
#     down = down.to(torch.bfloat16)

#     # add feedforward output back into residual stream
#     resid = resid + down


# def gemma3_vectors(
#         token_indices: torch.Tensor,
#         ask: Ask,
# )

def extract_weight_from_model(gemma: Gemma3ForCausalLM, name: str, tokens: torch.Tensor) -> torch.Tensor:
    pattern = re.compile(r'([a-z_]+)(\d*)')
    m = pattern.match(name)
    if not m:
        raise ValueError(f"Invalid name format: {name}")
    group1, group2 = m.groups()
    n_tokens, = tokens.shape
    if group2 == "":
        # no layer idx
        match group1:
            case "tokens":
                return tokens
            case "w_embedding":
                return gemma.model.embed_tokens.weight
            case "w_embed_scale":
                return getattr(gemma.model.embed_tokens, "embed_scale")
            case "local_cos":
                dummy = torch.zeros((), dtype=torch.bfloat16, device=tokens.device)
                return gemma.model.rotary_emb_local(dummy, torch.arange(n_tokens, device=tokens.device).unsqueeze(0))[0][0]
            case "local_sin":
                dummy = torch.zeros((), dtype=torch.bfloat16, device=tokens.device)
                return gemma.model.rotary_emb_local(dummy, torch.arange(n_tokens, device=tokens.device).unsqueeze(0))[1][0]
            case "local_attn_mask":
                result = torch.full((n_tokens, n_tokens), -torch.inf, dtype=torch.bfloat16, device=tokens.device)
                for i in range(n_tokens):
                    result[i, max(0, i+1 - SLIDING_WINDOW):i + 1] = 0
                return result
            case "global_cos":
                dummy = torch.zeros((), dtype=torch.bfloat16, device=tokens.device)
                return gemma.model.rotary_emb(dummy, torch.arange(n_tokens, device=tokens.device).unsqueeze(0))[0][0]
            case "global_sin":
                dummy = torch.zeros((), dtype=torch.bfloat16, device=tokens.device)
                return gemma.model.rotary_emb(dummy, torch.arange(n_tokens, device=tokens.device).unsqueeze(0))[1][0]
            case "global_attn_mask":
                return torch.triu(torch.full((n_tokens, n_tokens), -torch.inf, dtype=torch.bfloat16, device=tokens.device), diagonal=1)
            case _:
                raise ValueError(f"Unknown global parameter name: {name}")
    # Use the extracted groups to get the weight tensor from the model
    i = int(group2)
    layer = gemma.model.layers[i]
    assert isinstance(layer, Gemma3DecoderLayer)
    match group1:
        case "w_input_layernorm":
            return layer.input_layernorm.weight
        case "w_qnorm":
            return layer.self_attn.q_norm.weight
        case "w_knorm":
            return layer.self_attn.k_norm.weight
        case "wq":
            return layer.self_attn.q_proj.weight.reshape(N_KV, N_HEADS_PER_KV, D_HEAD, D_MODEL).permute(0, 1, 3, 2)
        case "wk":
            return layer.self_attn.k_proj.weight.reshape(N_KV, D_HEAD, D_MODEL).permute(0, 2, 1)
        case "wv":
            return layer.self_attn.v_proj.weight.reshape(N_KV, D_HEAD, D_MODEL).permute(0, 2, 1)
        case "wo":
            return layer.self_attn.o_proj.weight.reshape(D_MODEL, N_KV, N_HEADS_PER_KV, D_HEAD).permute(1, 2, 3, 0)
        case "pa_layernorm":
            return layer.post_attention_layernorm.weight
        case "w_pre_ff_layernorm":
            return layer.pre_feedforward_layernorm.weight
        case "w_gate":
            return layer.mlp.gate_proj.weight.T
        case "w_up":
            return layer.mlp.up_proj.weight.T
        case "w_down":
            return layer.mlp.down_proj.weight.T
        case "w_post_ff_layernorm":
            return layer.post_feedforward_layernorm.weight
        case _:
            raise ValueError(f"Unknown layer parameter name: {name}")

def get_shape(shape_names: tuple[str, ...], n_tokens: int) -> tuple[int, ...]:
    shape_map = {
        "vocab_size": VOCAB_SIZE,
        "n_tokens": n_tokens,
        "d_model": D_MODEL,
        "d_head": D_HEAD,
        "n_kv": N_KV,
        "n_heads_per_kv": N_HEADS_PER_KV,
        "intermediate_size": INTERMEDIATE_SIZE,
    }
    return tuple(shape_map[name] for name in shape_names)

@torch.no_grad()
def naive_calc(document: str):
    re_resid = re.compile(r'resid(\d+)')
    re_attn = re.compile(r'attn_weights(\d+)')
    tokenizer = AutoTokenizer.from_pretrained("google/gemma-3-1b-pt")
    model = AutoModelForCausalLM.from_pretrained("google/gemma-3-1b-pt", device_map="auto", dtype="bfloat16")
    assert isinstance(model, Gemma3ForCausalLM)
    tokens = tokenizer(document, return_tensors="pt").input_ids[0,:].to(model.device)
    model.config._attn_implementation = "eager"
    output = model(input_ids=tokens.unsqueeze(0), output_hidden_states=True, output_attentions=True)

    graph = full_graph()
    values:dict[str,torch.Tensor] = {}
    for node in graph:
        if node.calc is None:
            values[node.name] = extract_weight_from_model(model, node.name, tokens)
        else:
            inp = tuple(values[parent] for parent in node.parents)
            values[node.name] = node.calc(inp)
        assert values[node.name].shape == get_shape(node.shape, len(tokens)), f"Shape mismatch for {node.name}: expected {get_shape(node.shape, len(tokens))}, got {values[node.name].shape}"
        assert values[node.name].dtype == node.dtype, f"Dtype mismatch for {node.name}: expected {node.dtype}, got {values[node.name].dtype}"

        m = re_resid.match(node.name)
        if m:
            layer_idx = int(m.group(1))
            if layer_idx < N_LAYERS:
                hidden_state = output.hidden_states[layer_idx][0]
                resid_value = values[node.name]
                # if not torch.allclose(hidden_state, resid_value, atol=1e-2, rtol=1e-2):
                #     raise ValueError(f"Resid mismatch at layer {layer_idx}: model vs calculated")
                assert hidden_state.shape == resid_value.shape
                if (hidden_state != resid_value).any():
                    position = torch.nonzero(hidden_state != resid_value, as_tuple=False)[0]
                    print(position)
                    raise ValueError(f"Resid mismatch at layer {layer_idx}:\nmodel   {hidden_state}\nvs calc {resid_value}, position {position}, values {hidden_state[*position]} vs {resid_value[*position]}")

        m = re_attn.match(node.name)
        if m:
            layer_idx = int(m.group(1))
            if layer_idx < N_LAYERS: 
                output_attn = output.attentions[layer_idx][0].unsqueeze(0)
                our_attn = values[f"attn_weights{layer_idx}"]
                assert output_attn.shape == our_attn.shape, f"Shape mismatch for attention weights at layer {layer_idx}: expected {our_attn.shape}, got {output_attn.shape}"
                if (output_attn != our_attn).any():
                    position = torch.nonzero(output_attn != our_attn, as_tuple=False)[0]
                    print(position)
                    raise ValueError(f"Attention weights mismatch at layer {layer_idx}:\nmodel   {output_attn}\nvs calc {our_attn}, position {position}, values {output_attn[*position]} vs {our_attn[*position]}")
            
if __name__ == "__main__":
    doc = "In a distant future, humanity has spread across the stars, colonizing countless planets and establishing a vast interstellar civilization. Amidst this backdrop of technological marvels and cosmic wonders, a young explorer named Aria embarks on a journey that will change her life forever. Aria, driven by an insatiable curiosity and a desire to uncover the mysteries of the universe, sets out aboard her sleek starship, the Celestial Voyager. Her mission: to chart unexplored regions of space and document the wonders she encounters along the way."
    # doc = "Hello, world"
    naive_calc(doc)