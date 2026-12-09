# finch guide

Everything that didn't need to be in the README.

## Platforms & weights

Finch runs on 64-bit Linux, macOS (Apple Silicon and Intel), and Windows.

`finch download` fetches the `650m` model (0.7 GB) by default. Pass `3b` (2.9 GB, ~4× slower, more accurate) or `all`:

```bash
finch download 3b
finch download all --to /path/to/weights
```

Default weights locations:
- **Linux:** `~/.local/share/finch` (or `$XDG_DATA_HOME/finch`)
- **macOS:** `~/Library/Application Support/finch`
- **Windows:** `%LOCALAPPDATA%\finch`

Set `FINCH_HOME` to override. Finch also checks next to the binary and the current directory.

On Windows, double-clicking the standalone `finch.exe` opens the browser GUI directly.

## Inputs & output formats

- **Inputs:** plain FASTA, gzipped FASTA (`.fasta.gz`, `.faa.gz`, including multi-member / BGZF streams), UniProt/EMBL or GenBank/GenPept flat files, bare sequences, or `-` for stdin. Multiple files are read as one. Pass `--` before a filename starting with `-`.
- **Formats:** inferred from `-o FILE` extension or set explicitly with `--format`:
  - `tsv` / `csv`: `protein_id`, `go_id`, `go_name`, `score`, `raw_score`
  - `json`: single JSON array of protein objects
  - `jsonl`: one JSON object per protein per line (best for streaming)
  - `gaf`: standard 17-column GAF 2.2 with `!gaf-version: 2.2` header
  - `npz`: the whole score matrix as a NumPy file (below); needs `-o FILE`

### The whole score matrix (`-o scores.npz`)

A table lists the terms above a cutoff. For work on every score (benchmark metrics, calibration, ensembles, mutant scans), `-o scores.npz` writes all of them, as 32-bit floats, in a file `numpy.load` reads:

```python
z = numpy.load("scores.npz")
z["scores"]        # float32 (proteins, terms): propagated up the ontology, the tables' `score`
z["raw_scores"]    # float32 (proteins, terms): before propagation, the tables' `raw_score`
z["protein_ids"]   # (proteins,) in input order;  z["lengths"]: int32 residues
z["go_ids"]        # (terms,) in the model's order;  z["go_names"]
str(z["model"])    # the model that made them, e.g. "finch-650m";  str(z["finch_version"])
```

The rows are the proteins finch read, in the input's order, under the ids every other format gives them: a record it skips (no amino-acid letters, DNA; it says which) has no row, and a repeated id is numbered (`a`, `a_2`).

With the 650M and 3B models (8,739 terms, two matrices) the file is about 7 MB plus 70 KB per protein, written a protein at a time, so memory stays flat however many proteins there are. `--top`, `--min-score` and `--no-parents` do not apply (every term is there) and are refused. It is written by a run on this computer (not `--on NAME`), and a stopped run starts again rather than resuming (it leaves `scores.npz.partial`, which the next run replaces). From Python, `finch_engine.predict_matrix(...)` returns these arrays directly (the ids as `ids`).

### Attention weights (`--attention`)

`--attention` adds, for each protein, one weight per residue: how much of the model's pooled attention the residue gets, as a multiple of the protein's average (1.0 = average, so the weights of a protein average 1; 5.0 = five times the average residue). It is the quantity `finch gui` shades: a composite of the pooling heads' attention over the residues, each head counted by how sharply it is focused. It is not the transformer layers' residue-to-residue attention maps, and it is one set of weights per protein, the same whatever the term: it does not say which residues support a particular function. The weights are usually very uneven: most residues are well below 1 and a few far above (in a typical protein one residue holds about a fifth of the attention). Like the scores, the weights differ a little between devices (an NVIDIA card computes in 16 bits): typically by 0.2% of a protein's highest weight, more for a short protein whose attention is nearly even.

- `json` / `jsonl`: each protein gains `"sequence"` (as finch read it: the weights' positions) and `"attention"` (a list of numbers).
- `tsv` / `csv` / `gaf` with `-o FILE`: the table is unchanged, and a second table is written beside it (`results.tsv` -> `results.attention.tsv`; `results.csv` -> `results.attention.csv`, comma-separated; a name without one of finch's extensions gets `.attention.tsv` added): `protein_id`, `sequence`, `attention` (the weights separated by spaces), one row per protein. It resumes with the first.
- `npz`: arrays `attention` (float32) and `residues` (one letter each), the proteins' one after another: `numpy.split(z["attention"], numpy.cumsum(z["lengths"])[:-1])` gives one array per protein, and `z["residues"].tobytes().decode()` the sequences end to end, as finch read them.
- Printed on the terminal: a line `attention  ...` after each protein's terms.
- `finch gui`: the shading of a protein's sequence shows them; SAVE as `.jsonl` writes them.
- Python: `predict(..., attention=True)` adds `"sequence"` and `"attention"` to each protein; `predict_matrix(..., attention=True)` adds `"sequences"` and `"attention"`, a list of arrays.

**Each head's own weights (`--attention-heads`).** The model pools a protein's residues with several attention heads (four in the 650M and 3B models), and `--attention`'s weights are their mix. `--attention-heads` gives what `--attention` gives and, with it, every head's own weights, in the same unit (1.0 = the protein's average, so a head's weights average 1 too; divided by the protein's length they are the head's pooling weights, which sum to 1). The mix counts head j by its sharpness `max(0.02, 1 - H_j / ln(length))^2`, H_j being the entropy of the head's pooling weights, and divides by the sum of those. Like the mix, a head's weights are per protein, not per term.

- `json` / `jsonl`: `"attention_heads"`, a list per head, each of one number per residue.
- The second table beside a table: a fourth column `attention_heads`, the heads separated by `|` (each head's weights separated by spaces).
- `npz`: an array `attention_heads` (float32) of residues x heads, the proteins' residues one after another as in `attention`: `numpy.split(z["attention_heads"], numpy.cumsum(z["lengths"])[:-1])` gives one (residues, heads) array per protein.
- Printed on the terminal: lines `attention head 1  ...`, `attention head 2  ...` after the `attention` line.
- Python: `attention="heads"` in `predict`, `predict_matrix` and `Session`: `predict` adds `"attention_heads"` (a list per head) to each protein, `predict_matrix` a list of float32 arrays of (heads, residues).
- With `--on NAME` the remote needs finch 0.11.1 or later. The page does not show or save them.

## Streaming & resumable jobs

**Streaming stdin (`finch -`):** reads and emits lazily instead of buffering the whole input (memory grows only by the protein ids, to keep them unique):

```bash
zcat proteome.faa.gz | finch - --format jsonl > out.jsonl
```

Blank lines flush the current batch immediately while stdin stays open, so a blank line also ends the record it is in: remove blank lines inside records, or give such a file by name.

**Automatic resume (`-o FILE`):** file output writes to `FILE.partial` with a lightweight `FILE.partial.ckpt` checkpoint and renames atomically on completion. If a long job is killed, re-running the exact same command detects the matching run fingerprint and resumes from the last completed protein. Changing the input, model, format, report thresholds, `--attention` or `--attention-heads` starts fresh automatically.

## Python `Session`

One-shot `finch_engine.predict(...)` spawns `finch` per call. For repeated calls in a loop or service, `Session` keeps one warm process alive so the model loads once:

```python
with finch_engine.Session(model="650m", device="auto", top=20, min_score=0.01) as finch:
    for chunk in batches:
        preds = finch.predict(chunk)
```

Accepts a sequence string, list of sequences, `(id, seq)` tuples, `{id: seq}` dict, or a path to a `.fasta` / `.fasta.gz` file.

`predict_matrix(sequences, ...)` and `Session.predict_matrix(sequences)` take the same inputs and return every score as NumPy arrays (`numpy` must be installed; `predict` does not need it): a dict of `ids`, `lengths`, `go_ids`, `go_names`, `scores` and `raw_scores` (float32, proteins x terms) and `model`, and with `attention=True` also `sequences` and `attention` (with `attention="heads"`, `attention_heads` too). Sequences given in memory keep their rows: one finch cannot read has length 0 and a row of NaN (a FASTA file's unreadable records are skipped, as on the command line). A `Session` keeps the model loaded between calls, which is what a mutant scan wants:

```python
with finch_engine.Session(device="gpu") as finch:
    mutants = {f"{seq[i]}{i+1}{a}": seq[:i] + a + seq[i+1:] for i in range(len(seq)) for a in "ACDEFGHIKLMNPQRSTVWY" if a != seq[i]}
    scan = finch.predict_matrix({"wt": seq, **mutants})
    effect = scan["scores"][1:] - scan["scores"][0]          # (mutants, terms)
```

On an NVIDIA card the scores of a protein shorter than 64 residues depend slightly on which other proteins are computed with it (differences around 0.001, at most about 0.01 in our tests; none seen at 64 residues or more, none on the CPU), so for peptides effects that small are noise there: use `device="cpu"` when they matter.

## Browser GUI (`finch gui`)

Starts a local HTTP server bound strictly to `127.0.0.1` with a per-session random token:

```bash
finch gui [--port N] [--no-browser]
```

- Drag and drop `.fasta` or `.fasta.gz` files directly into the page.
- Click any GO term row to expand its specific-to-broader ontology lineage (with QuickGO links and raw pre-propagation scores where they differ).
- Click a protein's length (`N aa`) to toggle composite per-residue attention weights from the pooling heads across the sequence. Under **advanced**, **attention** turns this off (the sequence is then shown plain).
- **advanced** also has **CPU threads**, shown when the model runs on a processor (device cpu, or auto without a GPU): this computer's, or a remote's once it is connected.
- After a change of top terms, min score or specific only, RUN re-filters the predictions it kept, instantly, without re-running the model.
- **SAVE** writes the table of terms (`.tsv`, or `.csv`); a name ending in `.jsonl` (the dialog's second file type) writes JSON Lines instead, each protein with its sequence and attention weights: the file `finch FILE --format jsonl --attention` writes with the page's settings (specific only is `--no-parents`; `--min-score` and `--top` as on the page). With attention switched off under advanced, the lines hold the terms only. Chrome and Edge have the dialog; other browsers download the `.tsv`. A protein's sequence drawer has **copy weights** (that protein's weights, separated by spaces) in every browser.
- Large runs show 100 proteins at a time (**show 100 more**, **show 1,000 more**) with a box to find proteins by name or description; COPY and SAVE always give every protein.

## Remotes: a cluster or another computer (`--on NAME`)

finch can do the work on a computer you reach with ssh (a cluster's GPU node, a workstation) while the page, the input
and the results stay on yours. Name the remote once, and let finch install itself there:

```bash
finch remote add cluster login.example.edu "srun --gres=gpu:1 --time=2:00:00 finch serve"
finch remote setup cluster    # asks where to put it, which weights, then tests it
finch remote list             # also shows where the remotes file is
```

- The destination is anything `ssh` accepts (a host in `~/.ssh/config` works). ssh must log in without a password
  (a key); finch never prompts.
- The command starts `finch serve` there: just `finch serve` on a workstation, or through the scheduler on a cluster
  (Slurm `srun`, PBS `qsub -I`, LSF `bsub -Is`; not `sbatch`, which does not stay attached). finch knows no scheduler.
  Options for that computer go in the command (`finch serve --gpus all`); device `auto` means what it says.
- `finch remote setup` asks a few questions, each with a default in brackets (Enter takes it): the folder there (on
  a cluster, project storage rather than a small home folder; the 650m weights are 0.7 GB), which weights (650M,
  3B, both, none), and, if the remote has no internet, whether to send the files from this computer over ssh. It
  then shows the plan, asks to go ahead, installs this version's program (from the GitHub release, checked against
  its `SHA256SUMS`) and the weights (`finch download` there) into that folder, and offers to run `finch remote test`.
  Flags answer the questions for scripts (`--dir`, `--model`, `--copy`, `--yes`, `--no-test`; `finch remote --help`).
  Run it again after updating finch here: it only replaces what is out of date.
- It writes `home = FOLDER` into the remote's entry: a bare `finch` before `serve` in the command then runs
  `FOLDER/finch`, through any scheduler. A command that names its own finch (a full path) is run as written.
- Use it with `finch proteins.fasta -o out.tsv --on cluster`, `finch test --on cluster`, `predict(..., on="cluster")`,
  or the "computer" row in `finch gui` (`finch gui --on cluster` starts on it). The output is the same, to the byte,
  as a run on that computer.
- The connection, and a scheduler job with it (also one still waiting in the queue), ends when finch exits or is
  killed, when the page is closed (not reloaded), or after 15 idle minutes (`idle = MINUTES` in the file). Switching
  the page to this computer and back keeps the job: the page reconnects to it, model loaded.
- An ssh that cannot give a terminal: `terminal = no` in the file; a queued job is then given up only once it starts.
  `finch remote --help` has the rest.

## Diagnostics & scripting

```bash
finch test            # verify this machine's hardware against embedded reference scores
finch bench           # fixed-work throughput benchmark
finch info            # human-readable hardware + model summary
finch info --json     # machine-readable JSON with <1 ms structural model fingerprints
```

## Hardware backends

With `--device auto` (default), finch selects the best working backend in order:

1. **Apple Metal** (macOS) — `simdgroup_matrix` FP16 GEMM + tiled FlashAttention on Apple Silicon, FP32 fallback on Intel/AMD Macs.
2. **NVIDIA CUDA** — Hopper (`sm_90`) or Ampere+ (`sm_80+`) tensor-core kernels with dual-stream H2D / compute / D2H overlap and multi-GPU work-stealing (`--gpus auto|all|N|0,2`, respects `CUDA_VISIBLE_DEVICES`).
3. **Vulkan** — tiered kernels: `VK_KHR_cooperative_matrix` (`CoopMat`) → tiled SRAM FP16 → FP32 fallback. Where cooperative matrices exist, finch times them against the tiled tier at start-up and uses the faster.
4. **CPU** — exact `int16 × int8` SIMD kernels: AVX-512+VNNI, AVX2+VNNI, AVX2, ARM64 `i8mm` / `dotprod` / NEON, and scalar fallback.

Rough throughput with the 650M model: ~650 proteins/s on an NVIDIA H100, a few proteins/s on a laptop CPU.

Useful environment variables:
- `FINCH_HOME` — weights directory
- `FINCH_VK_TIER=coopmat|f16|fp32` — force a Vulkan kernel tier
- `FINCH_CUDA_SYNC=1` — disable CUDA stream lookahead
- `FINCH_TIMERS=1` — print per-stage timing breakdown to stderr
