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

Every protein's score for every GO term, as NumPy arrays (needs numpy), for work on the whole matrix:

    m = finch_engine.predict_matrix("proteins.fasta")
    m["scores"].shape                            # (proteins, terms); m["go_ids"] names the columns

Each one-shot call runs the finch program that came with this package (also the `finch` command) and reads its output.
"""
import collections
import json
import os
import shutil
import subprocess
import sys
import sysconfig
import tempfile
import threading

try:
    from importlib.metadata import version as _version

    __version__ = _version("finch-engine")
except Exception:  # pragma: no cover - not installed as a package
    __version__ = "unknown"

__all__ = ["predict", "predict_matrix", "Session", "download", "run", "binary", "FinchError", "__version__"]

_FILE_EXTS = (".fasta", ".fa", ".faa", ".fas", ".txt", ".gz")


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


def _cli_args(model=None, device="auto", top=None, min_score=None, specific=False, threads=None, gpus=None, on=None, attention=False, matrix=None):
    """finch's options for JSON Lines on its standard output, or (matrix: a file name) for an .npz file."""
    args = ["--format", "npz", "-o", matrix] if matrix else ["--format", "jsonl"]
    args += ["--device", str(device)]
    for flag, value in (("--model", model), ("--top", top), ("--min-score", min_score), ("--threads", threads), ("--gpus", gpus), ("--on", on)):
        if value is not None:
            args += [flag, str(value)]
    if specific:
        args.append("--no-parents")
    if attention not in (False, True, "heads"):
        raise ValueError('attention: True, False or "heads"')
    if attention:
        args.append("--attention-heads" if attention == "heads" else "--attention")
    return args


def _normalize_input(sequences):
    """Returns (file_path, None) for an existing file, or (None, [(name, seq), ...]) for in-memory sequences."""
    if isinstance(sequences, (str, os.PathLike)) and os.path.isfile(sequences):
        return os.path.abspath(os.fspath(sequences)), None
    if isinstance(sequences, os.PathLike) or (isinstance(sequences, str) and sequences.lower().endswith(_FILE_EXTS)):
        raise FileNotFoundError(os.fspath(sequences))
    if isinstance(sequences, str):
        pairs = [("query", sequences)]
    elif isinstance(sequences, dict):
        pairs = list(sequences.items())
    else:
        pairs = [(item[0], item[1]) if isinstance(item, (tuple, list)) else (str(i + 1), item) for i, item in enumerate(sequences)]
    return None, pairs


def _format_pairs_fasta(pairs):
    """Formats (name, seq) pairs using internal ids p0, p1, ... so arbitrary/repeated names round-trip cleanly.
    Empty sequences are sent as '-' (which Rust cleans to empty) so blank lines never appear mid-batch."""
    chunks = []
    for i, (_, s) in enumerate(pairs):
        if s is None or isinstance(s, (bytes, bytearray)):
            raise TypeError("sequence %d is %s, not text" % (i, type(s).__name__))
        clean_s = "".join(str(s).split())
        if ">" in clean_s:
            raise ValueError("sequence %d contains '>' (pass a FASTA file path instead of raw FASTA text)" % i)
        chunks.append(">p%d\n%s\n" % (i, clean_s or "-"))
    return "".join(chunks)


def predict(sequences, model=None, device="auto", top=None, min_score=None, specific=False, threads=None, gpus=None, on=None, attention=False):
    """Predicts GO molecular-function terms.

    sequences: a sequence, a list of sequences, a dict {id: sequence}, a list of (id, sequence) pairs, or the path of a
        FASTA file (plain or .gz, UniProt, or GenBank).
    model: a weights file, or "650m" / "3b" (default: the 650M weights from `download()`, or a finch*.safetensors next
        to the program or in the current folder).
    device: "auto" (an NVIDIA card, else another GPU, else the CPU), "gpu", "cpu", or as `finch --help` says.
    top, min_score: terms per protein (default all) and the lowest score kept (default 0.01).
    specific: drop a term when one of its more specific terms also reaches min_score.
    threads, gpus: CPU threads, NVIDIA cards (as finch's --threads and --gpus).
    on: the name of a remote (`finch remote add`; `finch remote setup` installs finch there): run there, e.g. on a
        cluster's GPU, over ssh; model is then "650m" or "3b" (the remote's weights).
    attention: also the attention weights, one per residue (finch's --attention): how much of the model's pooled
        attention a residue gets, as a multiple of the protein's average (1.0 = average; what finch gui shades).
        "heads": those, and each pooling head's own weights (finch's --attention-heads; the first are their mix),
        in the same unit: divided by the protein's length, a head's weights sum to 1.

    Returns one dict per protein, in the input's order: {"id", "length", "terms": [{"go_id", "go_name", "score",
    "raw_score"}, ...]}, terms best first (perhaps none); with attention also "sequence" (as finch read it: the
    weights' positions) and "attention" (a list of floats, one per residue), and with "heads" also
    "attention_heads" (a list per head, of one float per residue). Scores are as finch writes them, to four
    decimals. Of sequences given in memory, one finch could not read (no amino-acid letters, or DNA) has length 0 and
    no terms; if none can be read, FinchError. Of a FASTA file, such records are left out, and a repeated id is
    numbered (a, a_2), as on the command line: go by "id", not by position.
    """
    args = _cli_args(model=model, device=device, top=top, min_score=min_score, specific=specific, threads=threads, gpus=gpus, on=on, attention=attention)
    file_path, pairs = _normalize_input(sequences)
    if file_path is not None:
        lines = run(*args, "--", file_path).splitlines()
        return [_protein(json.loads(line), attention=attention) for line in lines if line.strip()]
    if not pairs:
        return []
    fasta = _format_pairs_fasta(pairs)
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
    return [_protein(got.get("p%d" % i, {"length": 0, "terms": []}), name, attention) for i, (name, _) in enumerate(pairs)]


def _drain_stderr(stream, lines, lock):
    """Keeps the last lines finch says (a Session's errors are among them)."""
    if stream is None:
        return
    try:
        for line in stream:
            stripped = line.strip()
            if stripped:
                with lock:
                    lines.append(stripped)
    except Exception:
        pass


def _numpy():
    try:
        import numpy
    except ImportError:
        raise ImportError("predict_matrix returns NumPy arrays: install numpy (pip install numpy)") from None
    return numpy


def _read_matrix(path, attention, names=None):
    """The .npz file finch wrote, as predict_matrix returns it. names: those of in-memory input, which finch saw as
    p0, p1, ...: a row for each, of NaN for one finch could not read."""
    np = _numpy()
    with np.load(path) as z:
        ids, lengths, scores, raw = z["protein_ids"].tolist(), z["lengths"], z["scores"], z["raw_scores"]
        go_ids, go_names, model = z["go_ids"].tolist(), z["go_names"].tolist(), str(z["model"])
        weights, letters = (z["attention"], z["residues"].tobytes().decode("ascii")) if attention else (None, None)
        own = z["attention_heads"] if attention == "heads" else None  # (residues of all proteins, heads)
    if attention:
        ends = np.cumsum(lengths).tolist()
        weights = np.split(weights, ends[:-1]) if len(ids) else []
        if own is not None:
            heads = own.shape[1]
            own = [np.ascontiguousarray(a.T) for a in np.split(own, ends[:-1])] if len(ids) else []
        sequences = [letters[a:b] for a, b in zip([0] + ends[:-1], ends)]
    if names is not None:
        rows = [int(i[1:]) for i in ids]
        if rows != list(range(len(names))):
            def spread(a):
                full = np.full((len(names),) + a.shape[1:], np.nan, dtype=a.dtype)
                full[rows] = a
                return full

            scores, raw = spread(scores), spread(raw)
            full_lengths = np.zeros(len(names), dtype=lengths.dtype)
            full_lengths[rows] = lengths
            lengths = full_lengths
            if attention:
                found, read = dict(zip(rows, weights)), dict(zip(rows, sequences))
                weights = [found.get(i, np.zeros(0, dtype=np.float32)) for i in range(len(names))]
                if own is not None:
                    found = dict(zip(rows, own))
                    own = [found.get(i, np.zeros((heads, 0), dtype=np.float32)) for i in range(len(names))]
                sequences = [read.get(i, "") for i in range(len(names))]
        ids = list(names)
    m = {"ids": ids, "lengths": lengths, "go_ids": go_ids, "go_names": go_names, "scores": scores, "raw_scores": raw, "model": model}
    if attention:
        m["sequences"], m["attention"] = sequences, weights
        if own is not None:
            m["attention_heads"] = own
    return m


def predict_matrix(sequences, model=None, device="auto", threads=None, gpus=None, attention=False):
    """Every protein's score for every GO term, as NumPy arrays (needs numpy): for benchmarking, ensembling, mutant
    scans. finch writes them to a temporary .npz file (its `-o scores.npz`), which is read and removed.

    sequences, model, device, threads, gpus: as for predict().
    attention: also the attention weights (True), and each pooling head's own ("heads"), as predict()'s.

    Returns a dict:
        "ids"         the proteins, in the input's order (N)
        "lengths"     int32 (N,): residues
        "go_ids"      the terms, in the model's order (T)
        "go_names"    their names (T)
        "scores"      float32 (N, T): the scores, propagated up the ontology (a term scores at least as much as its
                      more specific terms); these are predict()'s "score"
        "raw_scores"  float32 (N, T): the model's scores before that (predict()'s "raw_score")
        "model"       the model's name, e.g. "finch-650m"
        "sequences"   with attention: the sequences as finch read them (N; the weights' positions)
        "attention"   with attention=True: N float32 arrays, one value per residue
        "attention_heads"  with attention="heads": N float32 arrays of (heads, residues)
    Of sequences given in memory, one finch could not read (no amino-acid letters, or DNA) has length 0, rows of
    NaN, and no attention weights; if none can be read, FinchError. Of a FASTA file, such records are left out, and
    a repeated id is numbered (a, a_2), as on the command line: go by "ids", not by position.
    """
    _numpy()
    file_path, pairs = _normalize_input(sequences)
    folder = tempfile.mkdtemp(prefix="finch-")
    try:
        out = os.path.join(folder, "scores.npz")
        args = _cli_args(model=model, device=device, threads=threads, gpus=gpus, attention=attention, matrix=out)
        if file_path is not None:
            run(*args, "--", file_path)
            return _read_matrix(out, attention)
        if not pairs:
            raise FinchError("no protein sequences: the input is empty")
        try:
            run("-", *args, input=_format_pairs_fasta(pairs))
        except FinchError as e:
            if "no protein sequences" in str(e):
                raise FinchError("no protein sequences: none of the input has amino-acid letters") from None
            raise
        return _read_matrix(out, attention, [name for name, _ in pairs])
    finally:
        shutil.rmtree(folder, ignore_errors=True)


class Session:
    """A persistent finch process that keeps the model and device loaded across multiple predict() and
    predict_matrix() calls.

    Use as a context manager (recommended) or call close() when done so GPU memory is released:

        with finch_engine.Session(model="650m", device="auto") as finch:
            results = finch.predict(["MKTAYIAKQR...", "MVLSPADKTN..."])

    The options are predict()'s, set once for the session (attention too: every call then returns the weights). A
    call that is interrupted (Ctrl-C) ends the session: start another.
    """

    def __init__(self, model=None, device="auto", top=None, min_score=None, specific=False, threads=None, gpus=None, attention=False):
        cmd = [binary(), "-", *_cli_args(model=model, device=device, top=top, min_score=min_score, specific=specific, threads=threads, gpus=gpus, attention=attention)]
        self._attention = attention
        env = os.environ.copy()
        env["FINCH_STREAM_DELIM"] = "1"
        self._proc = subprocess.Popen(
            cmd,
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
            encoding="utf-8",
            errors="replace",
            bufsize=1,
            env=env,
        )
        self._stderr_lines = collections.deque(maxlen=64)
        self._stderr_lock = threading.Lock()
        # (the thread holds the stream and the lines, not the session: an unclosed session is closed when collected)
        self._stderr_thread = threading.Thread(target=_drain_stderr, args=(self._proc.stderr, self._stderr_lines, self._stderr_lock), name="finch-stderr", daemon=True)
        self._stderr_thread.start()
        self._lock = threading.Lock()
        self._closed = False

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
        return self._predict(sequences, None)

    def predict_matrix(self, sequences):
        """Every protein's score for every GO term, as NumPy arrays, using the already-loaded model and device.

        Accepts the same inputs and returns the same dict as `finch_engine.predict_matrix()` (the session's top,
        min_score and specific do not apply: every term is there).
        """
        _numpy()
        folder = tempfile.mkdtemp(prefix="finch-")
        try:
            return self._predict(sequences, os.path.join(folder, "scores.npz"))
        finally:
            shutil.rmtree(folder, ignore_errors=True)

    def _predict(self, sequences, matrix):
        """A request and its answer. matrix: the name of the .npz file finch writes the scores to, instead of
        answering with the proteins' terms. A request that is sent and not answered to its end (an interrupt, any
        error on the way) ends the session at once: its answer would be read as the next request's."""
        with self._lock:
            asked = [False]
            try:
                return self._exchange(sequences, matrix, asked)
            finally:
                if asked[0] and not self._closed:
                    self.close(now=True)

    def _exchange(self, sequences, matrix, asked):
        if True:
            if self._closed:
                raise FinchError("session is closed")
            if self._proc.poll() is not None:
                msg = self._error_message()
                self.close()
                raise FinchError(msg)

            file_path, pairs = _normalize_input(sequences)
            if file_path is not None:
                if "\n" in file_path or "\r" in file_path:
                    raise FinchError("file path contains a newline")
                payload = "@%s\n\n" % file_path
            else:
                if not pairs:
                    if matrix:
                        raise FinchError("no protein sequences: the input is empty")
                    return []
                payload = _format_pairs_fasta(pairs) + "\n"
            if matrix:
                payload = "%%npz %s\n%s" % (matrix, payload)

            write_err = []
            writer_thread = None
            asked[0] = True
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

            rows = []
            got = {}
            req_err = None
            while True:
                line = self._proc.stdout.readline()
                if not line:
                    if writer_thread is not None:
                        writer_thread.join(timeout=1.0)
                    msg = self._error_message()
                    self.close()
                    raise FinchError(msg)
                stripped = line.strip()
                if not stripped:
                    break
                r = json.loads(stripped)
                if "error" in r:
                    req_err = r["error"]
                elif file_path is not None or matrix:
                    rows.append(r)
                else:
                    got[r["protein_id"]] = r

            if writer_thread is not None:
                writer_thread.join(timeout=5.0)
                if write_err and not rows and not got and req_err is None:
                    msg = self._error_message()
                    self.close()
                    raise FinchError(msg)
            asked[0] = False  # answered to its end

            if req_err is not None:
                if "no protein sequences" in req_err:
                    raise FinchError("no protein sequences: none of the input has amino-acid letters")
                raise FinchError(req_err)

            if matrix:
                return _read_matrix(matrix, self._attention, None if file_path is not None else [name for name, _ in pairs])
            if file_path is not None:
                return [_protein(r, attention=self._attention) for r in rows]
            return [_protein(got.get("p%d" % i, {"length": 0, "terms": []}), name, self._attention) for i, (name, _) in enumerate(pairs)]

    def close(self, now=False):
        """Closes stdin so the finch subprocess exits cleanly and releases memory. now: without waiting for work it
        is doing."""
        if self._closed:
            return
        self._closed = True
        if now:
            try:
                self._proc.kill()
            except OSError:
                pass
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


def _protein(r, name=None, attention=False):
    p = {"id": r.get("protein_id") if name is None else name, "length": r["length"], "terms": r["terms"]}
    if attention:
        p["sequence"], p["attention"] = r.get("sequence", ""), r.get("attention", [])
    if attention == "heads":
        p["attention_heads"] = r.get("attention_heads", [])
    return p
