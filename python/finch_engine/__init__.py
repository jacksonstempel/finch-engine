"""finch from Python: GO molecular-function predictions for protein sequences.

    import finch_engine
    finch_engine.download()                      # the 650M weights, once (or download("3b"))
    results = finch_engine.predict(["MKTAYIAKQRQISFVKSHFSRQLEERLGLIEVQ", "MVLSPADKTNVKAAWGKVGAHAGEYGAEALERMF"])
    for r in results:
        print(r["id"], r["terms"][:3])

Each call runs the finch program that came with this package (also the `finch` command) and reads its JSON.
"""
import json
import os
import subprocess
import sys
import sysconfig

try:
    from importlib.metadata import version as _version

    __version__ = _version("finch-engine")
except Exception:  # pragma: no cover - not installed as a package
    __version__ = "unknown"

__all__ = ["predict", "download", "run", "binary", "FinchError", "__version__"]


class FinchError(RuntimeError):
    """finch stopped with an error; the message is what it said."""


def binary():
    """The path of the finch program installed with this package."""
    exe = "finch.exe" if os.name == "nt" else "finch"
    places = [sysconfig.get_path("scripts")]
    user = "nt_user" if os.name == "nt" else ("osx_framework_user" if sys.platform == "darwin" else "posix_user")
    try:
        places.append(sysconfig.get_path("scripts", scheme=user))
    except KeyError:
        pass
    places.append(os.path.join(os.path.dirname(sys.executable)))
    for p in places:
        if p and os.path.isfile(os.path.join(p, exe)):
            return os.path.join(p, exe)
    from shutil import which

    found = which(exe)
    if found:
        return found
    raise FileNotFoundError("the finch program was not found (reinstall finch-engine)")


def run(*args, input=None, check=True):
    """Runs `finch ARGS...`; returns its standard output as text (raises FinchError when it fails)."""
    p = subprocess.run([binary(), *map(str, args)], input=input, capture_output=True, text=True, encoding="utf-8", errors="replace")
    if check and p.returncode != 0:
        said = [line for line in p.stderr.splitlines() if line.strip()]
        raise FinchError(said[-1] if said else "finch stopped (exit code %d)" % p.returncode)
    return p.stdout


def download(model="650m", to=None):
    """Downloads weights (650m, 3b or all) into finch's folder (FINCH_HOME, else the user's data folder; or `to`),
    checked against their SHA-256; already there: checked only. Returns the path (a list for "all")."""
    out = run("download", model, *(["--to", to] if to else [])).split("\n")
    paths = [line for line in out if line.strip()]
    return paths if model == "all" else paths[-1]


def predict(sequences, model=None, device="auto", top=None, min_score=None, specific=False, threads=None, gpus=None):
    """Predicts GO molecular-function terms.

    sequences: a sequence, a list of sequences, a dict {id: sequence}, a list of (id, sequence) pairs, or the path of a
        FASTA file.
    model: a weights file, or "650m" / "3b" (default: the 650M weights from `download()`, or a finch*.safetensors next
        to the program or in the current folder).
    device: "auto" (an NVIDIA card, else another GPU, else the CPU), "gpu", "cpu", or as `finch --help` says.
    top, min_score: terms per protein (default all) and the lowest score kept (default 0.01).
    specific: drop a term when one of its more specific terms also reaches min_score.
    threads, gpus: CPU threads, NVIDIA cards (as finch's --threads and --gpus).

    Returns one dict per protein, in the input's order: {"id", "length", "terms": [{"go_id", "go_name", "score",
    "raw_score"}, ...]}, terms best first (perhaps none). A protein finch could not read (no amino-acid letters) has
    length 0 and no terms; if none can be read, FinchError.
    """
    args = ["--format", "jsonl", "--device", device]
    for flag, value in (("--model", model), ("--top", top), ("--min-score", min_score), ("--threads", threads), ("--gpus", gpus)):
        if value is not None:
            args += [flag, value]
    if specific:
        args.append("--no-parents")
    if isinstance(sequences, (str, os.PathLike)) and os.path.isfile(sequences):
        lines = run(*args, "--", os.path.abspath(os.fspath(sequences))).splitlines()
        return [_protein(json.loads(line)) for line in lines if line.strip()]
    if isinstance(sequences, os.PathLike) or (isinstance(sequences, str) and sequences.lower().endswith((".fasta", ".fa", ".faa", ".fas", ".txt"))):
        raise FileNotFoundError(os.fspath(sequences))
    if isinstance(sequences, str):
        pairs = [("query", sequences)]
    elif isinstance(sequences, dict):
        pairs = list(sequences.items())
    else:
        pairs = [(item[0], item[1]) if isinstance(item, (tuple, list)) else (str(i + 1), item) for i, item in enumerate(sequences)]
    if not pairs:
        return []
    # finch sees its own ids (p0, p1, ...), so that any id (with spaces, repeated) comes back as given
    chunks = []
    for i, (_, s) in enumerate(pairs):
        clean_s = "".join(str(s).split())
        if ">" in clean_s:
            raise ValueError("sequence %d contains '>' (pass a FASTA file path instead of raw FASTA text)" % i)
        chunks.append(">p%d\n%s\n" % (i, clean_s))
    fasta = "".join(chunks)
    got = {}
    try:
        out = run("-", *args, input=fasta)
    except FinchError as e:
        if "no protein sequences" in str(e):
            raise FinchError("no protein sequences: none of the input has amino-acid letters") from None
        raise
    for line in out.splitlines():
        if line.strip():
            r = json.loads(line)
            got[r["protein_id"]] = r
    return [_protein(got.get("p%d" % i, {"length": 0, "terms": []}), name) for i, (name, _) in enumerate(pairs)]


def _protein(r, name=None):
    return {"id": r.get("protein_id") if name is None else name, "length": r["length"], "terms": r["terms"]}
