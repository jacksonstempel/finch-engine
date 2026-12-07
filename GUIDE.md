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

## Streaming & resumable jobs

**Streaming stdin (`finch -`):** reads and emits lazily instead of buffering the whole input (memory grows only by the protein ids, to keep them unique):

```bash
zcat proteome.faa.gz | finch - --format jsonl > out.jsonl
```

Blank lines flush the current batch immediately while stdin stays open, so a blank line also ends the record it is in: remove blank lines inside records, or give such a file by name.

**Automatic resume (`-o FILE`):** file output writes to `FILE.partial` with a lightweight `FILE.partial.ckpt` checkpoint and renames atomically on completion. If a long job is killed, re-running the exact same command detects the matching run fingerprint and resumes from the last completed protein. Changing the input, model, format, or report thresholds starts fresh automatically.

## Python `Session`

One-shot `finch_engine.predict(...)` spawns `finch` per call. For repeated calls in a loop or service, `Session` keeps one warm process alive so the model loads once:

```python
with finch_engine.Session(model="650m", device="auto", top=20, min_score=0.01) as finch:
    for chunk in batches:
        preds = finch.predict(chunk)
```

Accepts a sequence string, list of sequences, `(id, seq)` tuples, `{id: seq}` dict, or a path to a `.fasta` / `.fasta.gz` file.

## Browser GUI (`finch gui`)

Starts a local HTTP server bound strictly to `127.0.0.1` with a per-session random token:

```bash
finch gui [--port N] [--no-browser]
```

- Drag and drop `.fasta` or `.fasta.gz` files directly into the page.
- Click any GO term row to expand its specific-to-broader ontology lineage (with QuickGO links and raw pre-propagation scores where they differ).
- Click a protein's length (`N aa`) to toggle composite per-residue attention weights from the pooling heads across the sequence. Under **advanced**, **attention** turns this off (the sequence is then shown plain).
- **advanced** also has **CPU threads**, shown when the model runs on a processor (device cpu, or auto without a GPU): this computer's, or a remote's once it is connected.
- Changing `--top`, `--min-score`, or specific-only re-filters cached predictions instantly without re-running the model.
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
