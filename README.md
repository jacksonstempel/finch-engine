# finch

GO molecular-function predictions for protein sequences. One program, CPU or GPU, no dependencies.

## Install

```bash
pip install finch-engine
finch download
```

Without Python, grab the standalone binary and weights from [Hugging Face](https://huggingface.co/ut-ornl-cmb/finch-engine).

## Run

```bash
finch MKTAYIAKQRQISFVKSHFSRQLEERLGLIEVQ    # one sequence
finch proteins.fasta -o results.tsv        # FASTA (or .fasta.gz) to table
finch gui                                  # local browser interface
```

## Python

```python
import finch_engine

results = finch_engine.predict(["MKTAYIAKQRQISFVKSHFSRQLEERLGLIEVQ", "MVLSPADKTNVKAAWGKVGAHAGEYGAEALERMF"])
for r in results:
    print(r["id"], [(t["go_id"], t["score"]) for t in r["terms"][:3]])
```

`predict` takes a sequence, list, `{id: sequence}` dict, or FASTA path. For repeated calls without reloading the model:

```python
with finch_engine.Session() as finch:
    results = finch.predict({"p1": "MKTAYIAKQRQISFVKSHFSRQLEERLGLIEVQ"})
```

## Options

| option | what it does |
|---|---|
| `-o FILE` / `--format F` | `tsv`, `csv`, `json`, `jsonl`, or `gaf` |
| `--top N`, `--min-score X` | max terms per protein, score cutoff |
| `--no-parents` | most specific terms only |
| `--model 650m\|3b\|FILE` | `650m` (default) or `3b` (`finch download 3b`) |
| `--device auto\|gpu\|cpu` | Metal, CUDA, Vulkan, or CPU |
| `--gpus`, `--threads` | NVIDIA cards, CPU threads |

See `finch --help` or [GUIDE.md](https://github.com/jacksonstempel/finch-engine/blob/main/GUIDE.md) for streaming, resumable jobs, the GUI, and hardware details.

Scores are 0–1 and propagated up the GO hierarchy. **These are deployment models trained on all available annotations, including benchmark test proteins. Do not use them to report benchmark results.**

MIT license ([LICENSE](LICENSE)). Weights on [Hugging Face](https://huggingface.co/ut-ornl-cmb/finch-engine).
