"""Smoke and integration tests for `finch_engine.Session` against `testdata/tiny/finch-tiny.safetensors`."""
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


if __name__ == "__main__":
    unittest.main()
