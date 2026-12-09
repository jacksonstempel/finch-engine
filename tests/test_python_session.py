"""Smoke and integration tests for `finch_engine.Session` against `testdata/tiny/finch-tiny.safetensors`."""
import gc
import gzip
import os
import pathlib
import sys
import tempfile
import unittest

ROOT = pathlib.Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "python"))

import finch_engine  # noqa: E402

TINY_MODEL = str(ROOT / "testdata" / "tiny" / "finch-tiny.safetensors")


class SessionTests(unittest.TestCase):
    def test_three_consecutive_calls_on_one_warm_session(self):
        seq_a = "MKTAYIAKQRQISFVKSHFSRQLEERLGLIEVQ"
        seq_b = "MVLSPADKTNVKAAWGKVGAHAGEYGAEALERMF"
        seq_c = "ACDEFGHIKLMNPQRSTVWYACDEFGHIKLMNPQ"

        ref_1 = finch_engine.predict([seq_a, seq_b], model=TINY_MODEL, device="cpu", top=5)
        ref_2 = finch_engine.predict({"prot_c": seq_c}, model=TINY_MODEL, device="cpu", top=5)
        ref_3 = finch_engine.predict(seq_a, model=TINY_MODEL, device="cpu", top=5)

        with finch_engine.Session(model=TINY_MODEL, device="cpu", top=5) as finch:
            pid = finch._proc.pid
            r1 = finch.predict([seq_a, seq_b])
            self.assertEqual(finch._proc.pid, pid)
            self.assertIsNone(finch._proc.poll())

            r2 = finch.predict({"prot_c": seq_c})
            self.assertEqual(finch._proc.pid, pid)
            self.assertIsNone(finch._proc.poll())

            r3 = finch.predict(seq_a)
            self.assertEqual(finch._proc.pid, pid)
            self.assertIsNone(finch._proc.poll())

            self.assertEqual(r1, ref_1)
            self.assertEqual(r2, ref_2)
            self.assertEqual(r3, ref_3)

        self.assertEqual(finch._proc.returncode, 0)
        with self.assertRaises(finch_engine.FinchError):
            finch.predict([seq_a])

    def test_empty_dna_mixed_and_recovery(self):
        dna = "ATGGCGATTGCGACCGGTAAA"
        mixed = [("ok1", "MKTAYIAKQR"), ("empty", "---123"), ("dna", dna), ("ok2", "MVLSPADKTN")]
        ref = finch_engine.predict(mixed, model=TINY_MODEL, device="cpu", top=5)

        with finch_engine.Session(model=TINY_MODEL, device="cpu", top=5) as finch:
            self.assertEqual(finch.predict([]), [])
            got = finch.predict(mixed)
            self.assertEqual(got, ref)
            self.assertEqual(got[1], {"id": "empty", "length": 0, "terms": []})
            self.assertEqual(got[2], {"id": "dna", "length": 0, "terms": []})

            # All-empty and all-DNA raise FinchError without killing the warm session
            with self.assertRaises(finch_engine.FinchError):
                finch.predict(["---", "XXX"])
            with self.assertRaises(finch_engine.FinchError):
                finch.predict([dna])

            # Session is still alive and responsive
            self.assertIsNone(finch._proc.poll())
            after = finch.predict([("still_alive", "MKTAYIAKQR")])
            self.assertEqual(after[0]["id"], "still_alive")
            self.assertEqual(after[0]["length"], 10)

    def test_large_batch_fasta_file_and_lifecycle(self):
        # Large payload (> 4096 bytes) exercises async stdin writer thread without pipe deadlock
        many = [(f"p{i}", "MKTAYIAKQRQISFVKSHFSRQLEERLGLIEVQ" * 4) for i in range(45)]
        with finch_engine.Session(model=TINY_MODEL, device="cpu", top=3) as finch:
            res = finch.predict(many)
            self.assertEqual(len(res), len(many))
            self.assertEqual([r["id"] for r in res], [name for name, _ in many])
            self.assertTrue(all(r["length"] == 132 for r in res))

            # FASTA file path (.fasta and .fasta.gz) works identically on a warm session
            with tempfile.NamedTemporaryFile("w", suffix=".fasta", delete=False) as tf:
                tf.write(">f1\nMKTAYIAKQR\n>f1\nMVLSPADKTN\n")
                fasta_path = tf.name
            gz_path = fasta_path + ".gz"
            with gzip.open(gz_path, "wb") as gf:
                gf.write(b">f1\nMKTAYIAKQR\n>f1\nMVLSPADKTN\n")
            try:
                ref_file = finch_engine.predict(fasta_path, model=TINY_MODEL, device="cpu", top=3)
                self.assertEqual(finch.predict(fasta_path), ref_file)
                self.assertEqual(finch.predict(gz_path), ref_file)
                self.assertEqual(finch_engine.predict(gz_path, model=TINY_MODEL, device="cpu", top=3), ref_file)
            finally:
                os.unlink(fasta_path)
                os.unlink(gz_path)

            # Nonexistent .fasta.gz raises FileNotFoundError (not treated as a raw sequence)
            with self.assertRaises(FileNotFoundError):
                finch.predict("/nonexistent/missing.fasta.gz")
            with self.assertRaises(FileNotFoundError):
                finch_engine.predict("/nonexistent/missing.fasta.gz", model=TINY_MODEL, device="cpu")
            # Session stays healthy after FileNotFoundError
            self.assertIsNone(finch._proc.poll())

        # Open and immediately close without predicting exits cleanly
        with finch_engine.Session(model=TINY_MODEL, device="cpu") as unused:
            pass
        self.assertEqual(unused._proc.returncode, 0)

        # Bad model path surfaces a clean FinchError from stderr
        with finch_engine.Session(model="/nonexistent/model.safetensors", device="cpu") as bad:
            with self.assertRaises(finch_engine.FinchError) as ctx:
                bad.predict(["MKTAYIAKQR"])
            self.assertIn("no weights file", str(ctx.exception))


class SessionEndTests(unittest.TestCase):
    seq = "MKTAYIAKQRQISFVKSHFSRQLEERLGLIEVQ"

    def test_an_interrupted_call_ends_the_session(self):
        # (its answer would be read as the next call's)
        class Interrupted:
            def readline(self):
                raise KeyboardInterrupt
            def close(self):
                pass

        for matrix in (False, True):
            finch = finch_engine.Session(model=TINY_MODEL, device="cpu")
            self.assertEqual(finch.predict(self.seq)[0]["length"], 33)
            proc, out = finch._proc, finch._proc.stdout
            proc.stdout = Interrupted()
            try:
                with self.assertRaises(KeyboardInterrupt):
                    if matrix:
                        finch.predict_matrix(self.seq)  # (without numpy: ImportError before anything is sent)
                    else:
                        finch.predict(self.seq)
            except AssertionError:
                if not matrix:
                    raise
                proc.stdout = out
                finch.close()
                continue
            finally:
                out.close()
            self.assertIsNotNone(proc.poll())
            with self.assertRaisesRegex(finch_engine.FinchError, "session is closed"):
                finch.predict(self.seq)

    def test_a_refused_request_does_not(self):
        with finch_engine.Session(model=TINY_MODEL, device="cpu") as finch:
            for bad in (None, b"MKTAYIAK"):
                with self.assertRaises(TypeError):
                    finch.predict([("a", self.seq), ("b", bad)])
                with self.assertRaises(TypeError):
                    finch_engine.predict([("a", self.seq), ("b", bad)], model=TINY_MODEL, device="cpu")
            with self.assertRaises(finch_engine.FinchError):
                finch.predict("12345")
            self.assertEqual(finch.predict(self.seq)[0]["length"], 33)

    def test_an_unclosed_session_is_closed_when_collected(self):
        finch = finch_engine.Session(model=TINY_MODEL, device="cpu")
        finch.predict(self.seq)
        proc = finch._proc
        del finch
        gc.collect()
        self.assertIsNotNone(proc.poll())


class AttentionTests(unittest.TestCase):
    def test_attention_weights(self):
        seqs = [("a b", "MKTAYIAKQRQISFVKSHFSRQLEERLGLIEVQ"), ("empty", "---"), ("one", "M")]
        plain = finch_engine.predict(seqs, model=TINY_MODEL, device="cpu", top=4)
        got = finch_engine.predict(seqs, model=TINY_MODEL, device="cpu", top=4, attention=True)
        for p, g, (_, seq) in zip(plain, got, seqs):
            self.assertEqual({k: g[k] for k in p}, p)
        self.assertEqual(got[0]["sequence"], seqs[0][1])
        self.assertEqual(len(got[0]["attention"]), 33)
        self.assertAlmostEqual(sum(got[0]["attention"]) / 33, 1.0, places=3)
        self.assertEqual((got[1]["sequence"], got[1]["attention"]), ("", []))
        self.assertEqual(got[2]["attention"], [1.0])
        self.assertNotIn("attention", plain[0])
        with finch_engine.Session(model=TINY_MODEL, device="cpu", top=4, attention=True) as finch:
            self.assertEqual(finch.predict(seqs), got)


try:
    import numpy as np
except ImportError:
    np = None


@unittest.skipIf(np is None, "numpy is not installed")
class HeadsTests(unittest.TestCase):
    seqs = [("a", "MKTAYIAKQRQISFVKSHFSRQLEERLGLIEVQ"), ("none", "12345"), ("b", "MVLSPADKTNVKAAWGKVGAHAGEYGAEALERMF")]

    def test_the_heads_own_weights(self):
        got = finch_engine.predict(self.seqs, model=TINY_MODEL, device="cpu", attention="heads")
        composite = finch_engine.predict(self.seqs, model=TINY_MODEL, device="cpu", attention=True)
        heads = len(got[0]["attention_heads"])
        self.assertGreater(heads, 1)
        for p, c, (_, seq) in zip(got, composite, self.seqs):
            self.assertEqual({k: v for k, v in p.items() if k != "attention_heads"}, c)
            if p["length"] == 0:
                self.assertEqual(p["attention_heads"], [])
                continue
            self.assertEqual([len(h) for h in p["attention_heads"]], [len(seq)] * heads)
            for h in p["attention_heads"]:
                self.assertAlmostEqual(sum(h) / len(h), 1.0, places=3)
        self.assertNotIn("attention_heads", composite[0])
        with self.assertRaises(ValueError):
            finch_engine.predict(self.seqs, model=TINY_MODEL, device="cpu", attention="head")
        with finch_engine.Session(model=TINY_MODEL, device="cpu", attention="heads") as finch:
            self.assertEqual(finch.predict(self.seqs), got)

    def test_in_the_matrix(self):
        try:
            import numpy as np
        except ImportError:
            self.skipTest("numpy is not installed")
        rows = finch_engine.predict(self.seqs, model=TINY_MODEL, device="cpu", attention="heads")
        m = finch_engine.predict_matrix(self.seqs, model=TINY_MODEL, device="cpu", attention="heads")
        heads = len(rows[0]["attention_heads"])
        self.assertEqual([a.shape for a in m["attention_heads"]], [(heads, 33), (heads, 0), (heads, 34)])
        self.assertEqual([len(a) for a in m["attention"]], [33, 0, 34])
        for a, r in zip(m["attention_heads"], rows):
            if a.shape[1]:
                self.assertTrue(np.allclose(a, np.array(r["attention_heads"]), atol=6e-5))
        self.assertNotIn("attention_heads", finch_engine.predict_matrix(self.seqs, model=TINY_MODEL, device="cpu", attention=True))
        with finch_engine.Session(model=TINY_MODEL, device="cpu", attention="heads") as finch:
            again = finch.predict_matrix(self.seqs)
            self.assertTrue(all(np.array_equal(a, b) for a, b in zip(again["attention_heads"], m["attention_heads"])))


class MatrixTests(unittest.TestCase):
    seqs = [("a b", "MKTAYIAKQRQISFVKSHFSRQLEERLGLIEVQ"), ("empty", "---123"), ("b", "MVLSPADKTNVKAAWGKVGAHAGEYGAEALERMF")]

    def check_against_terms(self, m, rows):
        """The matrix has what predict() gives with every term (min_score 0), to its four decimals."""
        column = {g: j for j, g in enumerate(m["go_ids"])}
        for i, r in enumerate(rows):
            if r["length"] == 0:
                self.assertTrue(np.isnan(m["scores"][i]).all() and np.isnan(m["raw_scores"][i]).all())
                continue
            self.assertEqual(len(r["terms"]), len(m["go_ids"]))
            for t in r["terms"]:
                j = column[t["go_id"]]
                self.assertEqual(m["go_names"][j], t["go_name"])
                self.assertAlmostEqual(float(m["scores"][i, j]), t["score"], delta=6e-5)
                self.assertAlmostEqual(float(m["raw_scores"][i, j]), t["raw_score"], delta=6e-5)

    def test_matrix_matches_the_terms(self):
        rows = finch_engine.predict(self.seqs, model=TINY_MODEL, device="cpu", min_score=0, attention=True)
        m = finch_engine.predict_matrix(self.seqs, model=TINY_MODEL, device="cpu", attention=True)
        self.assertEqual(m["ids"], ["a b", "empty", "b"])
        self.assertEqual(m["lengths"].tolist(), [33, 0, 34])
        self.assertEqual(m["lengths"].dtype, np.int32)
        terms = len(m["go_ids"])
        self.assertEqual(len(m["go_names"]), terms)
        for k in ("scores", "raw_scores"):
            self.assertEqual((m[k].shape, m[k].dtype), ((3, terms), np.float32))
        self.assertTrue((m["scores"][[0, 2]] >= m["raw_scores"][[0, 2]]).all())
        self.check_against_terms(m, rows)
        self.assertEqual([len(a) for a in m["attention"]], [33, 0, 34])
        self.assertEqual(m["sequences"], [self.seqs[0][1], "", self.seqs[2][1]])
        self.assertTrue(m["model"])
        for a, r in zip(m["attention"], rows):
            self.assertTrue(np.allclose(a, r["attention"], atol=6e-5))
        plain = finch_engine.predict_matrix(self.seqs[0][1], model=TINY_MODEL, device="cpu")
        self.assertTrue("attention" not in plain and "sequences" not in plain)

    def test_file_input_and_the_cli_file(self):
        with tempfile.TemporaryDirectory() as d:
            fasta = os.path.join(d, "in.fasta.gz")
            with gzip.open(fasta, "wt") as f:
                f.write(">q1 first\nMKTAYIAKQRQISFVKSHFSRQLEERLGLIEVQ\n>q2\nMVLSPADKTNVKAAWGKVGAHAGEYGAEALERMF\n")
            m = finch_engine.predict_matrix(fasta, model=TINY_MODEL, device="cpu")
            self.assertEqual(m["ids"], ["q1", "q2"])
            self.check_against_terms(m, finch_engine.predict(fasta, model=TINY_MODEL, device="cpu", min_score=0))
            # the file finch writes is one numpy.load reads as it is
            out = os.path.join(d, "scores.npz")
            finch_engine.run(fasta, "-o", out, "--attention", "--model", TINY_MODEL, "--device", "cpu")
            with np.load(out) as z:
                self.assertEqual(sorted(z.files), ["attention", "finch_version", "go_ids", "go_names", "lengths", "model", "protein_ids", "raw_scores", "residues", "scores"])
                self.assertEqual(z["residues"].tobytes().decode(), "MKTAYIAKQRQISFVKSHFSRQLEERLGLIEVQ" + "MVLSPADKTNVKAAWGKVGAHAGEYGAEALERMF")
                self.assertEqual((str(z["model"]), str(z["finch_version"])), (m["model"], finch_engine.run("--version").split()[1]))
                self.assertEqual(z["protein_ids"].tolist(), ["q1", "q2"])
                self.assertEqual(z["go_ids"].tolist(), m["go_ids"])
                self.assertTrue(np.array_equal(z["scores"], m["scores"]) and np.array_equal(z["raw_scores"], m["raw_scores"]))
                self.assertEqual(z["attention"].shape, (int(z["lengths"].sum()),))
            import zipfile

            with zipfile.ZipFile(out) as z:
                self.assertIsNone(z.testzip())

    def test_session_matrix(self):
        ref = finch_engine.predict_matrix(self.seqs, model=TINY_MODEL, device="cpu", attention=True)
        with finch_engine.Session(model=TINY_MODEL, device="cpu", top=3, attention=True) as finch:
            pid = finch._proc.pid
            m = finch.predict_matrix(self.seqs)
            for k in ("scores", "raw_scores", "lengths"):
                self.assertTrue(np.array_equal(m[k], ref[k], equal_nan=True), k)
            self.assertEqual((m["ids"], m["go_ids"], m["go_names"]), (ref["ids"], ref["go_ids"], ref["go_names"]))
            self.assertTrue(all(np.array_equal(a, b) for a, b in zip(m["attention"], ref["attention"])))
            # predict() and predict_matrix() in turn, on the one process; a request that fails leaves it working
            self.assertEqual(len(finch.predict(self.seqs)[0]["terms"]), 3)
            with self.assertRaises(finch_engine.FinchError):
                finch.predict_matrix(["---"])
            one = finch.predict_matrix({"only": self.seqs[2][1]})
            self.assertTrue(np.array_equal(one["scores"][0], ref["scores"][2]))
            # more proteins than one batch of the reader's
            many = finch.predict_matrix([self.seqs[0][1]] * 300)
            self.assertEqual(many["scores"].shape, (300, len(ref["go_ids"])))
            self.assertTrue((many["scores"] == ref["scores"][0]).all())
            self.assertEqual(finch._proc.pid, pid)
            self.assertIsNone(finch._proc.poll())


if __name__ == "__main__":
    unittest.main()
