"""finch from Python: GO molecular-function predictions for protein sequences.

    import finch_engine
    finch_engine.download()                      # the 650M weights, once (or download("3b"))
    results = finch_engine.predict(["MKTAYIAKQRQISFVKSHFSRQLEERLGLIEVQ", "MVLSPADKTNVKAAWGKVGAHAGEYGAEALERMF"])
    for r in results:
        print(r["id"], r["terms"][:3])

For repeated calls without reloading the model, use a persistent Session:

    with finch_engine.Session(model="650m") as finch:
        r1 = finch.predict(["MKTAYIAKQRQISFVKSHFSRQLEERLGLIEVQ"])
        r2 = finch.predict(["MVLSPADKTNVKAAWGKVGAHAGEYGAEALERMF"])

Each one-shot call runs the finch program that came with this package (also the `finch` command) and reads its JSON.
"""
import collections
import json
import os
import subprocess
import sys
import sysconfig
import threading

try:
    from importlib.metadata import version as _version

    __version__ = _version("finch-engine")
except Exception:  # pragma: no cover - not installed as a package
    __version__ = "unknown"

__all__ = ["predict", "Session", "download", "run", "binary", "FinchError", "__version__"]

_AA_LETTERS = frozenset("ACDEFGHIKLMNPQRSTVWY")
_MAX_RESIDUES = 100_000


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


def _cli_args(model=None, device="auto", top=None, min_score=None, specific=False, threads=None, gpus=None):
    args = ["--format", "jsonl", "--device", str(device)]
    for flag, value in (("--model", model), ("--top", top), ("--min-score", min_score), ("--threads", threads), ("--gpus", gpus)):
        if value is not None:
            args += [flag, str(value)]
    if specific:
        args.append("--no-parents")
    return args


def _clean_seq(seq):
    """Mirrors `seq::clean` in Rust: strip whitespace/ASCII digits/gaps, uppercase, drop one trailing '*'."""
    s = "".join(c for c in str(seq) if not c.isspace() and not ("0" <= c <= "9") and c not in "-.").upper()
    if s.endswith("*"):
        s = s[:-1]
    return s


def _has_amino_acid(cleaned):
    return any(c in _AA_LETTERS for c in cleaned)


def _is_nucleotide(cleaned):
    """Mirrors `seq::is_nucleotide` in Rust."""
    n = len(cleaned)
    if n < 20:
        return False
    acgtun = sum(1 for c in cleaned if c in "ACGTUN")
    if acgtun * 10 < n * 9:
        return False
    bases = sum(1 for group in ("A", "C", "G", "TU") if sum(1 for c in cleaned if c in group) * 20 >= n)
    return bases >= 3


def _read_fasta_pairs(path):
    with open(path, "rb") as f:
        raw = f.read()
    if raw.startswith(b"\x1f\x8b"):
        raise FinchError("%s: a gzip-compressed file: unzip it first" % path)
    if raw.startswith(b"\xff\xfe"):
        text = raw[2:].decode("utf-16-le", errors="replace")
    elif raw.startswith(b"\xfe\xff"):
        text = raw[2:].decode("utf-16-be", errors="replace")
    elif raw.startswith(b"\xef\xbb\xbf"):
        text = raw[3:].decode("utf-8", errors="replace")
    else:
        try:
            text = raw.decode("utf-8")
        except UnicodeDecodeError:
            text = raw.decode("latin-1")
    if "\0" in text:
        raise FinchError("%s: not a text file; give a plain FASTA file" % path)
    lines = text.replace("\r\n", "\n").replace("\r", "\n").split("\n")
    if not any(l.lstrip().startswith(">") for l in lines):
        return [("query", text)]
    records = []
    cur_id = None
    cur_chunks = []
    for raw_line in lines:
        line = raw_line.strip()
        if not line:
            continue
        if line.startswith(">"):
            if cur_id is not None:
                records.append((cur_id, "".join(cur_chunks)))
            header = line[1:].strip()
            cur_id = header.split()[0] if header else "seq%d" % len(records)
            cur_chunks = []
        else:
            if cur_id is None:
                raise FinchError("%s: sequence data before the first '>' header" % path)
            cur_chunks.append(line)
    if cur_id is not None:
        records.append((cur_id, "".join(cur_chunks)))
    return records


def _dedup_names(names):
    seen = set()
    taken = set(names)
    next_k = {}
    out = []
    for name in names:
        if name not in seen:
            seen.add(name)
            out.append(name)
        else:
            k = next_k.get(name, 2)
            while True:
                cand = "%s_%d" % (name, k)
                k += 1
                if cand not in taken and cand not in seen:
                    break
            next_k[name] = k
            seen.add(cand)
            out.append(cand)
    return out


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
    args = _cli_args(model=model, device=device, top=top, min_score=min_score, specific=specific, threads=threads, gpus=gpus)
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


class Session:
    """A persistent finch process that keeps the model and device loaded across multiple predict() calls.

    Use as a context manager (recommended) or call close() when done so GPU memory is released:

        with finch_engine.Session(model="650m", device="auto") as finch:
            results = finch.predict(["MKTAYIAKQR...", "MVLSPADKTN..."])
    """

    def __init__(self, model=None, device="auto", top=None, min_score=None, specific=False, threads=None, gpus=None):
        cmd = [binary(), "-", *_cli_args(model=model, device=device, top=top, min_score=min_score, specific=specific, threads=threads, gpus=gpus)]
        self._proc = subprocess.Popen(
            cmd,
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
            encoding="utf-8",
            errors="replace",
            bufsize=1,
        )
        self._stderr_lines = collections.deque(maxlen=64)
        self._stderr_lock = threading.Lock()
        self._stderr_thread = threading.Thread(target=self._drain_stderr, name="finch-stderr", daemon=True)
        self._stderr_thread.start()
        self._lock = threading.Lock()
        self._closed = False
        self._seq_counter = 0

    def _drain_stderr(self):
        stream = self._proc.stderr
        if stream is None:
            return
        try:
            for line in stream:
                stripped = line.strip()
                if stripped:
                    with self._stderr_lock:
                        self._stderr_lines.append(stripped)
        except Exception:
            pass

    def _error_message(self):
        try:
            self._proc.wait(timeout=1.0)
        except subprocess.TimeoutExpired:
            pass
        self._stderr_thread.join(timeout=1.0)
        with self._stderr_lock:
            last = self._stderr_lines[-1] if self._stderr_lines else None
        if last:
            return last
        rc = self._proc.returncode
        return "finch stopped (exit code %d)" % rc if rc is not None else "finch stopped unexpectedly"

    def predict(self, sequences):
        """Predicts GO molecular-function terms using the already-loaded model and device.

        Accepts the same inputs and returns the same list of dicts as `finch_engine.predict()`.
        """
        with self._lock:
            if self._closed:
                raise FinchError("session is closed")
            if self._proc.poll() is not None:
                msg = self._error_message()
                self.close()
                raise FinchError(msg)

            from_file = False
            if isinstance(sequences, (str, os.PathLike)) and os.path.isfile(sequences):
                pairs = _read_fasta_pairs(os.fspath(sequences))
                from_file = True
            elif isinstance(sequences, os.PathLike) or (isinstance(sequences, str) and sequences.lower().endswith((".fasta", ".fa", ".faa", ".fas", ".txt"))):
                raise FileNotFoundError(os.fspath(sequences))
            elif isinstance(sequences, str):
                pairs = [("query", sequences)]
            elif isinstance(sequences, dict):
                pairs = list(sequences.items())
            else:
                pairs = [(item[0], item[1]) if isinstance(item, (tuple, list)) else (str(i + 1), item) for i, item in enumerate(sequences)]

            if not pairs:
                return []

            to_send = []
            mapped = []
            any_nucleotide = False
            for i, (name, raw_s) in enumerate(pairs):
                if not from_file:
                    clean_s = "".join(str(raw_s).split())
                    if ">" in clean_s:
                        raise ValueError("sequence %d contains '>' (pass a FASTA file path instead of raw FASTA text)" % i)
                cleaned = _clean_seq(raw_s)
                if not _has_amino_acid(cleaned):
                    mapped.append((name, None))
                elif _is_nucleotide(cleaned):
                    any_nucleotide = True
                    mapped.append((name, None))
                elif len(cleaned) > _MAX_RESIDUES:
                    raise FinchError("%s has %d residues; finch takes proteins of at most %d" % (name, len(cleaned), _MAX_RESIDUES))
                else:
                    pid = "p%d" % self._seq_counter
                    self._seq_counter += 1
                    to_send.append((pid, cleaned))
                    mapped.append((name, pid))

            if not to_send:
                if any_nucleotide:
                    raise FinchError("DNA or RNA: finch takes protein sequences")
                raise FinchError("no protein sequences: none of the input has amino-acid letters")

            if from_file:
                valid = [(name, pid) for name, pid in mapped if pid is not None]
                deduped = _dedup_names([name for name, _ in valid])
                mapped = [(name, pid) for name, (_, pid) in zip(deduped, valid)]

            # Trailing blank line flushes the batch immediately in `finch -`
            payload = "".join(">%s\n%s\n" % (pid, seq) for pid, seq in to_send) + "\n"
            expected = len(to_send)

            write_err = []
            writer_thread = None
            if len(payload) > 4096:
                def _write_payload():
                    try:
                        self._proc.stdin.write(payload)
                        self._proc.stdin.flush()
                    except OSError as e:
                        write_err.append(e)

                writer_thread = threading.Thread(target=_write_payload, name="finch-stdin", daemon=True)
                writer_thread.start()
            else:
                try:
                    self._proc.stdin.write(payload)
                    self._proc.stdin.flush()
                except OSError:
                    msg = self._error_message()
                    self.close()
                    raise FinchError(msg) from None

            got = {}
            while len(got) < expected:
                line = self._proc.stdout.readline()
                if not line:
                    if writer_thread is not None:
                        writer_thread.join(timeout=1.0)
                    msg = self._error_message()
                    self.close()
                    raise FinchError(msg)
                stripped = line.strip()
                if stripped:
                    r = json.loads(stripped)
                    got[r["protein_id"]] = r

            if writer_thread is not None:
                writer_thread.join(timeout=5.0)
                if write_err and len(got) < expected:
                    msg = self._error_message()
                    self.close()
                    raise FinchError(msg)

            return [_protein(got.get(pid, {"length": 0, "terms": []}), name) for name, pid in mapped]

    def close(self):
        """Closes stdin so the finch subprocess exits cleanly and releases memory."""
        if self._closed:
            return
        self._closed = True
        try:
            if self._proc.stdin is not None:
                self._proc.stdin.close()
        except OSError:
            pass
        try:
            self._proc.wait(timeout=5.0)
        except subprocess.TimeoutExpired:
            self._proc.terminate()
            try:
                self._proc.wait(timeout=2.0)
            except subprocess.TimeoutExpired:
                self._proc.kill()
                self._proc.wait(timeout=2.0)
        for stream in (self._proc.stdout, self._proc.stderr):
            if stream is not None:
                try:
                    stream.close()
                except OSError:
                    pass
        self._stderr_thread.join(timeout=1.0)

    def __enter__(self):
        return self

    def __exit__(self, exc_type, exc, tb):
        self.close()
        return False

    def __del__(self):
        try:
            self.close()
        except Exception:
            pass


def _protein(r, name=None):
    return {"id": r.get("protein_id") if name is None else name, "length": r["length"], "terms": r["terms"]}
