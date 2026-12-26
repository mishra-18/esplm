import torch
from transformers import AutoModelForCausalLM, BitsAndBytesConfig
import os
import struct
import numpy as np

model = AutoModelForCausalLM.from_pretrained(
    "StentorLabs/Stentor3-20M",
    dtype="float16",
    trust_remote_code=True,
)
print("Model loaded..")
def quantize_weights(wei, group_size=128):
    row, col = wei.shape
    n_groups = (col + group_size - 1) // group_size
    # initializing q, dq, scales
    q = torch.zeros(row, col)
    dq = torch.zeros(row, col)
    scales = torch.zeros(row, n_groups)
    for gi in range(n_groups):
        # get the group segment
        a, b = gi * group_size, min((gi + 1) * group_size, col)
        x = wei[:, a:b]
        sc = (x.abs().max(dim=1, keepdim=True)[0] / 7).clamp_min(1e-8)
        seg = torch.clamp(torch.round(x / sc), min=-7, max=7)
        q[:, a:b] = seg
        dq[:, a:b] = seg * sc
        scales[:, gi] = sc.squeeze()
    # pack things up
    codes = (q + 8).to(torch.uint8).numpy()
    packed = np.zeros((row, (col + 1) // 2), dtype=np.uint8)
    lo = codes[:, 0::2]
    hi = codes[:, 1::2]
    packed[:, : lo.shape[1]] = lo
    packed[:, : hi.shape[1]] |= (hi << 4)
    scales = scales.numpy().astype(np.float16)
    return packed, dq, scales

sd = model.state_dict()
plan = []
def add(name, quant):
    plan.append((name, sd[name], quant))
n_layers = model.config.num_hidden_layers
add("model.embed_tokens.weight", True)
for i in range(n_layers):
    p = f"model.layers.{i}."
    add(p + "self_attn.q_proj.weight", True)
    add(p + "self_attn.k_proj.weight", True)
    add(p + "self_attn.v_proj.weight", True)
    add(p + "self_attn.o_proj.weight", True)
    add(p + "mlp.gate_proj.weight", True)
    add(p + "mlp.up_proj.weight", True)
    add(p + "mlp.down_proj.weight", True)
    add(p + "input_layernorm.weight", False)
    add(p + "post_attention_layernorm.weight", False)
add("model.norm.weight", False)
add("lm_head.weight", True)

blobs = []
for name, t, q in plan:
    if q:
        packed, dq, scales = quantize_weights(t)
        blobs.append(("Q", name, t.shape, packed, scales))
    else:
        blobs.append(("F", name, t.shape, t.contiguous().numpy().astype(np.float16), None))

MAGIC = 0x004C444C  # "LDL\0"
FORMAT_VERSION = 1
HEADER_BYTES = 60
FLAG_TIED_HEAD = 0
GROUP = 128
cfg = model.config
# write binary
os.makedirs("weights", exist_ok=True)
path = os.path.join("weights", "model.bin")
with open(path, "wb") as f:
    flags = FLAG_TIED_HEAD
    vocab_size = cfg.vocab_size
    f.write(struct.pack("<IIII", MAGIC, FORMAT_VERSION, HEADER_BYTES, flags))
    f.write(struct.pack("<II", vocab_size, vocab_size))
    for v in [cfg.hidden_size, cfg.num_hidden_layers, cfg.num_attention_heads, cfg.head_dim,
              cfg.intermediate_size, cfg.max_position_embeddings, cfg.num_key_value_heads, GROUP]:
        f.write(struct.pack("<i", v))
    f.write(struct.pack("<f", cfg.rope_parameters["rope_theta"]))
    for blob in blobs:
        kind, _, _, packed, scales = blob
        if kind == "Q":
            f.write(struct.pack("<i", GROUP))
            f.write(b"\x00"*(-f.tell() % 16)) # padding the bytes so address is 16 bytes aligned
            f.write(packed.tobytes())
            f.write(scales.tobytes())
        else:
            f.write(packed.tobytes())
size = os.path.getsize(path)
print(f"Saved {size/1e6:.2f} MB at {path}")
