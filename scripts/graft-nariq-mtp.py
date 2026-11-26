from hashlib import sha256
from pathlib import Path
import argparse
import os
from tempfile import TemporaryDirectory

from gguf import GGUFEndian, GGUFReader, GGUFValueType, GGUFWriter

def value(reader, key, default=None):
    field = reader.fields.get(key)
    return field.contents() if field is not None else default


def require(condition, description):
    if not condition:
        raise ValueError(description)


parser = argparse.ArgumentParser(description="Graft the Qwen3.5 MTP block onto a NariQ GGUF.")
parser.add_argument("base", type=Path)
parser.add_argument("donor", type=Path)
parser.add_argument("output", type=Path)
args = parser.parse_args()

base = GGUFReader(args.base)
donor = GGUFReader(args.donor)
output = args.output
require(base.endianess == donor.endianess == GGUFEndian.LITTLE, "Expected little-endian GGUFs")
for reader in (base, donor):
    require(value(reader, "general.architecture") == "qwen35", "Expected qwen35 architecture")

blocks_key = "qwen35.block_count"
nextn_key = "qwen35.nextn_predict_layers"
recurrent_key = "qwen35.attention.recurrent_layers"
n_base = value(base, blocks_key)
n_nextn = value(donor, nextn_key)
require(n_base == 64 and value(base, nextn_key, 0) == 0, "Expected NariQ with 64 trunk blocks")
require(n_nextn == 1 and value(donor, blocks_key) == n_base + n_nextn, "Unexpected donor block counts")
for key in sorted(set(base.fields) | set(donor.fields)):
    if key.startswith("qwen35.") and key not in (blocks_key, nextn_key, recurrent_key):
        require(value(base, key) == value(donor, key), f"Architecture mismatch: {key}")

recurrent = value(base, recurrent_key)
interval = value(donor, "qwen35.full_attention_interval")
expected_recurrent = [(i + 1) % interval != 0 for i in range(n_base)]
require(recurrent == expected_recurrent, "Trunk recurrent-layer layout differs")
require(value(donor, recurrent_key, expected_recurrent + [False]) == expected_recurrent + [False],
        "Donor MTP must use full attention")
for suffix in ("model", "tokens", "merges", "token_type", "bos_token_id", "eos_token_id", "padding_token_id"):
    key = "tokenizer.ggml." + suffix
    require(value(base, key) == value(donor, key), f"Tokenizer mismatch: {key}")

def hp(suffix):
    return value(base, "qwen35." + suffix)

h = hp("embedding_length")
f = hp("feed_forward_length")
k = hp("attention.key_length")
v = hp("attention.value_length")
nh = hp("attention.head_count")
nkv = hp("attention.head_count_kv")
prefix = f"blk.{n_base}."
expected = {
    "attn_norm.weight": (h,),
    "post_attention_norm.weight": (h,),
    "attn_q.weight": (h, 2 * k * nh),
    "attn_k.weight": (h, k * nkv),
    "attn_v.weight": (h, v * nkv),
    "attn_output.weight": (v * nh, h),
    "attn_q_norm.weight": (k,),
    "attn_k_norm.weight": (k,),
    "ffn_gate.weight": (h, f),
    "ffn_down.weight": (f, h),
    "ffn_up.weight": (h, f),
    "nextn.eh_proj.weight": (2 * h, h),
    "nextn.enorm.weight": (h,),
    "nextn.hnorm.weight": (h,),
    "nextn.shared_head_norm.weight": (h,),
}
donor_tensors = {t.name: t for t in donor.tensors}
base_tensors = {t.name: t for t in base.tensors}
selected = {name: t for name, t in donor_tensors.items() if name.startswith(prefix)}
require(set(selected) == {prefix + suffix for suffix in expected}, "Unexpected donor MTP tensor names")
for suffix, dims in expected.items():
    require(tuple(selected[prefix + suffix].shape) == dims, f"Shape mismatch: {prefix + suffix}")

vocab = len(value(base, "tokenizer.ggml.tokens"))
require(tuple(base_tensors["token_embd.weight"].shape) == (h, vocab), "NariQ embedding shape differs")
require(value(base, "trellis.lm_head_bands") == 16 and "output.weight" not in base_tensors,
        "Expected NariQ output split into trellis bands")
require(sum(int(t.shape[1]) for t in base.tensors if t.name.startswith("output.band") and t.name.endswith(".weight")) == vocab,
        "NariQ output vocabulary shape differs")
require(not (base_tensors.keys() & selected.keys()), "MTP tensors collide with NariQ")
for name, tensor in selected.items():
    print(name, tuple(map(int, tensor.shape)), tensor.tensor_type.name, flush=True)
print(f"Base tensors={len(base_tensors)}, MTP tensors={len(selected)}, vocabulary rows={vocab}, "
      f"MTP bytes={sum(t.n_bytes for t in selected.values())}", flush=True)

require(not output.exists(), f"Output already exists: {output}")
with TemporaryDirectory(prefix=".graft-mtp-", dir=output.parent) as tmpdir:
    tmp = Path(tmpdir) / output.name
    writer = GGUFWriter(tmp, "qwen35")
    writer.data_alignment = int(base.alignment)
    updates = {blocks_key: n_base + n_nextn, nextn_key: n_nextn, recurrent_key: recurrent + [False]}
    for key, field in base.fields.items():
        if key.startswith("GGUF.") or key == "general.architecture":
            continue
        subtype = field.types[1] if field.types[0] == GGUFValueType.ARRAY else None
        writer.add_key_value(key, updates.get(key, field.contents()), field.types[0], subtype)
    if nextn_key not in base.fields:
        writer.add_key_value(nextn_key, n_nextn, donor.fields[nextn_key].types[0])

    combined = {**base_tensors, **selected}
    for name, tensor in combined.items():
        writer.add_tensor_info(name, tensor.data.shape, tensor.data.dtype, tensor.n_bytes, tensor.tensor_type)
    writer.write_header_to_file()
    writer.write_kv_data_to_file()
    writer.write_ti_data_to_file()
    for tensor in combined.values():
        writer.write_tensor_data(tensor.data)
    writer.close()

    result = GGUFReader(tmp)
    require(result.alignment == base.alignment and len(result.tensors) == len(combined), "Output GGUF header mismatch")
    for key, field in result.fields.items():
        if key.startswith("GGUF."):
            continue
        if key in updates:
            require(field.contents() == updates[key], f"Updated metadata mismatch: {key}")
        else:
            old = base.fields[key]
            require(field.types == old.types and len(field.parts) == len(old.parts)
                    and all(memoryview(a).cast("B") == memoryview(b).cast("B") for a, b in zip(field.parts, old.parts)),
                    f"Metadata changed: {key}")
    for actual in result.tensors:
        original = combined[actual.name]
        require(actual.tensor_type == original.tensor_type
                and tuple(actual.shape) == tuple(original.shape)
                and sha256(actual.data).digest() == sha256(original.data).digest(),
                f"Tensor changed: {actual.name}")
    os.link(tmp, output)
    print(f"Verified {len(combined)} tensors byte-for-byte and original metadata: {output}", flush=True)
