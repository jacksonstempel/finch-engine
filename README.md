# finch

GO molecular-function predictions for protein sequences. One program, CPU or GPU, nothing else to install.

## Install

```
pip install finch-engine
finch download            # the 650M weights (0.7 GB), once; "finch download 3b" for the larger model
```

Linux, macOS (Apple Silicon and Intel) and Windows, 64-bit. Weights go to `~/.local/share/finch` (Linux),
`~/Library/Application Support/finch` (macOS) or `%LOCALAPPDATA%\finch` (Windows); set `FINCH_HOME` to put them
elsewhere.

Without Python: download `finch` (Linux) or `finch.exe` (Windows) and `finch-650m.safetensors` from
[Hugging Face](https://huggingface.co/ut-ornl-cmb/finch-engine) into one folder. On Windows, double-click
`finch.exe` to open the graphical interface.

## Use

```
finch MKTAYIAKQRQISFVKSHFSRQLEERLGLIEVQ      # one sequence: prints its top terms
finch proteins.fasta -o results.tsv          # a table (.csv, .json and .jsonl work too)
finch gui                                    # a page in your browser
```

From Python:

```python
import finch_engine

for r in finch_engine.predict(["MKTAYIAKQRQISFVKSHFSRQLEERLGLIEVQ", "MVLSPADKTNVKAAWGKVGAHAGEYGAEALERMF"]):
    print(r["id"], [(t["go_id"], t["score"]) for t in r["terms"][:3]])
```

`predict` takes a sequence, a list, a dict `{id: sequence}` or a FASTA path, and returns one result per protein in
order. Give it many proteins at once: each call starts finch.

## Options

| option | meaning |
|---|---|
| `-o FILE` | write a table instead of printing; the format follows the name (`.tsv`, `.csv`, `.json`, `.jsonl`) |
| `--format F` | `tsv`, `csv`, `json` or `jsonl`, to the standard output without `-o` |
| `--top N`, `--min-score X` | terms per protein, lowest score kept |
| `--no-parents` | only the most specific terms |
| `--model 650m\|3b\|FILE` | which weights: 650M (default, fast) or 3B (more accurate, about 4x slower) |
| `--device auto\|gpu\|cpu` | auto: Metal on macOS, else an NVIDIA GPU, else another GPU, else the CPU |
| `--gpus`, `--threads` | which NVIDIA cards, how many CPU threads |

`finch test` checks this computer against reference scores, `finch bench` measures its speed, and `finch info` shows
what finch sees. `finch --help` lists everything.

Scores run from 0 to 1 and are propagated up the ontology, so a term scores at least as much as its more specific
terms. Speed: about 650 proteins/s with the 650M model on an NVIDIA H100, a few per second on a laptop CPU.

**These are deployment models trained on all available annotations, including benchmark test proteins. Do not use
them to report benchmark results.**

## License

MIT (see `LICENSE`). The weights are distributed separately on Hugging Face.
