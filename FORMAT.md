# The weights file

A normal [safetensors](https://github.com/huggingface/safetensors) file (8-byte little-endian header length, JSON
header, raw little-endian tensors), written by `tools/pack.py`. Python: `safetensors.numpy.load_file(path)`.

## Tensors

| name | type, shape | meaning |
|---|---|---|
| `embed` | F32 (33, width) | token embeddings, already times 0.88 (ESM2's token-dropout factor at inference) |
| `layer.N.ln1.weight/.bias` | F32 (width) | LayerNorm before attention |
| `layer.N.qkv.weight` | I8 (3 width, width) | query, key, value rows, in that order |
| `layer.N.qkv.scale/.bias` | F32 (3 width) | the query rows' scale and bias already carry head_dim^-0.5 |
| `layer.N.out.*` | I8 (width, width) + F32 | attention output projection |
| `layer.N.ln2.*` | F32 (width) | LayerNorm before the MLP |
| `layer.N.fc1.*` | I8 (ffn, width) + F32 | MLP in (then tanh-GELU) |
| `layer.N.fc2.*` | I8 (width, ffn) + F32 | MLP out |
| `final_ln.*` | F32 (width) | LayerNorm after the last layer |
| `rotary.cos`, `rotary.sin` | F32 (1024, head_dim / 2) | rotary tables by position in the window |
| `pool` | F32 (pool_heads, width) | folded pooling keys x queries, already divided by sqrt(key_dim) |
| `head.ln.*` | F32 ((1 + pool_heads) width) | head LayerNorm |
| `head.dense.*`, `head.out.*` | I8 + F32 | head: Linear, exact GELU, Linear |
| `selftest.scores` | F32 (sequences, terms) | propagated scores the engine must reproduce for the built-in sequences (`finch test`; the key keeps its first name, so that published files stay valid) |

A linear layer is `y[o] = scale[o] * sum_k weight[o, k] * x[k] + bias[o]`; `weight` is int8 in -127..127,
`scale[o] = max_k |W[o, k]| / 127` of the original FP32 row.

## Metadata (strings)

- `finch_format`: `1`.
- `config`: JSON: `name`, `width`, `layers`, `heads`, `ffn`, `pool_heads`, `head_hidden`, `terms`, `ln_eps`, `window`
  (residues per window at most), `vocab` (token strings), `cls`, `eos`, `unk` (token ids), `source` (the training
  package's config).
- `go_terms`: one line per output column: GO id, tab, name.
- `go_is_a`: one line per is_a edge inside the vocabulary: child id, tab, parent id.
- `selftest_sequences`: one sequence per line, longest first.

## The model

Per protein: clean the sequence (upper case, no whitespace, one trailing `*` removed). Up to `window` (1,022)
residues it is one window; a longer one is covered by full windows starting at residues 0, 766, 1532, ... (`window`
minus 256 apart) plus a last window ending at the last residue. Each window is `<cls> residues <eos>` with positions
restarting at 0 and is encoded on its own. The windows' residue states are then joined: window i hands over to window
i + 1 over the last 256 residues of window i, where the state is (1 - w) earlier + w later with w = 1/257, ...,
256/257; elsewhere one window supplies the state (the earlier one before its hand-over, then the later one). The 256 is
fixed in the programs (`seq::OVERLAP`, predict.py's `OVERLAP`), not stored in the file. Encoder
(pre-LayerNorm ESM2): `x += out(attention(qkv(ln1(x))))`, `x += fc2(gelu_tanh(fc1(ln2(x))))`, then `final_ln`.
Attention: rotary on q and k, softmax(q . k) within the window. Pooling over the protein's joined residues (no `<cls>`,
`<eos>`): the mean, and per pooling head the softmax(h . pool[j])-weighted mean. Head, sigmoid, then each term takes
the maximum over itself and its is_a descendants.
