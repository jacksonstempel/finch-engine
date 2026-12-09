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

Every protein's score for every term, as NumPy arrays (for benchmarks, ensembles, mutant scans):

```python
m = finch_engine.predict_matrix("proteins.fasta")     # or finch.predict_matrix(...) in a Session
m["scores"]        # float32 (proteins, terms); m["ids"] and m["go_ids"] name the rows and columns
```

## On a cluster or another computer

finch can run on a computer you reach with ssh, such as a cluster's GPU node, while you work on your own: the page,
the input and the results stay with you. Say once how to start it there, and let finch install itself:

```
finch remote add cluster login.example.edu "srun --gres=gpu:1 --time=2:00:00 finch serve"
finch remote setup cluster
```

`setup` asks where to put finch there (project storage is better than a small home folder) and which weights,
shows its plan, installs them and tests it. The destination is what you give `ssh` (a host from `~/.ssh/config` works; it must work
without a password); the command is how that computer starts `finch serve`: just `finch serve` on a workstation,
through the scheduler on a cluster. Then `finch proteins.fasta -o results.tsv --on cluster`,
`predict(..., on="cluster")` from Python, or pick `cluster` under "computer" in `finch gui`. The connection, and the
cluster job with it, ends when finch closes, after 15 idle minutes, or if finch is killed.

## Options

| option | what it does |
|---|---|
| `-o FILE` / `--format F` | `tsv`, `csv`, `json`, `jsonl`, `gaf`, or `npz` (every score, as a NumPy file) |
| `--top N`, `--min-score X` | max terms per protein, score cutoff |
| `--no-parents` | most specific terms only |
| `--attention` | also the per-residue attention weights (what `finch gui` shades) |
| `--attention-heads` | those, and each pooling head's own weights |
| `--model 650m\|3b\|FILE` | `650m` (default) or `3b` (`finch download 3b`) |
| `--device auto\|gpu\|cpu` | Metal, CUDA, Vulkan, or CPU |
| `--gpus`, `--threads` | NVIDIA cards, CPU threads |
| `--on NAME` | run on a remote: another computer or a cluster over ssh (`finch remote add`) |

See `finch --help` or [GUIDE.md](https://github.com/jacksonstempel/finch-engine/blob/main/GUIDE.md) for streaming, resumable jobs, the GUI, and hardware details.

Scores are 0–1 and propagated up the GO hierarchy. **These are deployment models trained on all available annotations, including benchmark test proteins. Do not use them to report benchmark results.**

MIT license ([LICENSE](LICENSE)). Weights on [Hugging Face](https://huggingface.co/ut-ornl-cmb/finch-engine).
