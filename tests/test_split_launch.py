"""Unit tests for the split reporter `pbench-launch` embeds.

The reporter turns the two MPI launches of one distributed run into the single CSV, gates
JSON and `verify` sentinel the callers expect, so its argv rewriting and its composition
rules are checked here without an MPI run.
"""

import importlib.util
import pathlib
import unittest

REPORTER = pathlib.Path(__file__).resolve().parents[1] / "pbench" / "launcher" / "split_launch.py"


def load_reporter():
    spec = importlib.util.spec_from_file_location("pbench_split_launch", REPORTER)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


class ArgumentRewritingTest(unittest.TestCase):
    def setUp(self):
        self.reporter = load_reporter()
        self.argv = [
            "verify", "--regime", "dist-3d", "--threads", "4",
            "--n", "32x32x32", "--batch", "1", "--dtype", "f32,f64",
            "--family", "dist_c2c_a2a,dist_mixed_c2c_r2r_a2a",
            "--rows", "rustfft,fftw", "--csv", "/tmp/out.csv",
        ]

    def test_keeps_every_other_argument_in_place(self):
        child = self.reporter.with_family(self.argv, ["dist_c2c_a2a"])
        self.assertEqual(
            child,
            [
                "verify", "--regime", "dist-3d", "--threads", "4",
                "--n", "32x32x32", "--batch", "1", "--dtype", "f32,f64",
                "--family", "dist_c2c_a2a",
                "--rows", "rustfft,fftw", "--csv", "/tmp/out.csv",
            ],
        )
        redirected = self.reporter.with_output(child, "--csv", "/tmp/.tmp.out.csv")
        self.assertEqual(redirected[-1], "/tmp/.tmp.out.csv")
        self.assertEqual(redirected[-2], "--csv")

    def test_flags_absent_stay_absent(self):
        argv = ["gates", "--regime", "dist-3d", "--family", "a,b"]
        self.assertEqual(self.reporter.with_output(argv, "--csv", "/tmp/x"), argv)

    def test_private_path_sits_beside_the_final_file(self):
        self.assertEqual(
            self.reporter.private_path("/run/out.csv", "native"),
            "/run/.tmp.out.csv.native-{}".format(self.reporter.os.getpid()),
        )

    def test_family_order_follows_the_caller(self):
        self.assertEqual(
            self.reporter.family_order(self.argv),
            {"dist_c2c_a2a": 0, "dist_mixed_c2c_r2r_a2a": 1},
        )


HEADER = "regime,family,dtype,order,m,n,k,batch,row,threads,note\n"


def row(family, row_name, note=""):
    return "dist-3d,{},{},,32,32,32,1,{},1,{}\n".format(family, "f64", row_name, note)


class CompositionTest(unittest.TestCase):
    def setUp(self):
        self.reporter = load_reporter()
        self.directory = pathlib.Path(self.enterContext(__import__("tempfile").TemporaryDirectory()))

    def write(self, name, text):
        path = self.directory / name
        path.write_text(text)
        return str(path)

    def test_csv_is_one_header_in_caller_order(self):
        order = {"dist_c2c_a2a": 0, "dist_mixed_c2c_r2r_a2a": 1}
        parts = [
            self.reporter.read_csv_parts(
                self.write("native.csv", HEADER + row("dist_c2c_a2a", "fftw") + row("dist_c2c_a2a", "rustfft"))
            ),
            self.reporter.read_csv_parts(
                self.write("legacy.csv", HEADER + row("dist_mixed_c2c_r2r_a2a", "fftw"))
            ),
        ]
        final = str(self.directory / "out.csv")
        self.reporter.compose_csv(parts, order, final)
        self.assertEqual(
            pathlib.Path(final).read_text(),
            HEADER
            + row("dist_c2c_a2a", "fftw")
            + row("dist_c2c_a2a", "rustfft")
            + row("dist_mixed_c2c_r2r_a2a", "fftw"),
        )

    def test_csv_rejects_a_family_outside_family_list(self):
        parts = [self.reporter.read_csv_parts(self.write("a.csv", HEADER + row("dist_other", "fftw")))]
        with self.assertRaises(SystemExit):
            self.reporter.compose_csv(parts, {"dist_c2c_a2a": 0}, str(self.directory / "out.csv"))

    def test_csv_rejects_a_header_mismatch(self):
        parts = [
            self.reporter.read_csv_parts(self.write("a.csv", HEADER)),
            self.reporter.read_csv_parts(self.write("b.csv", "regime,family\n")),
        ]
        with self.assertRaises(SystemExit):
            self.reporter.compose_csv(parts, {"dist_c2c_a2a": 0}, str(self.directory / "out.csv"))

    def test_affinity_sidecars_must_agree(self):
        left = self.write("left.affinity", "observed_cpus: 0-15\nplacement: declared\n")
        right = self.write("right.affinity", "observed_cpus: 0-15\nplacement: declared\n")
        final = str(self.directory / "out.csv.affinity")
        self.reporter.compose_affinity(left, right, final)
        self.assertEqual(
            pathlib.Path(final).read_text(), "observed_cpus: 0-15\nplacement: declared\n"
        )
        other = self.write("other.affinity", "observed_cpus: 0-3\nplacement: declared\n")
        with self.assertRaises(SystemExit):
            self.reporter.compose_affinity(left, other, final)

    def test_gates_merges_cells_in_caller_order(self):
        import json

        order = {"dist_c2c_a2a": 0, "dist_mixed_c2c_r2r_a2a": 1}
        template = {"library_commit": "abc", "library_dirty": False, "observed_cpus": "0-15"}
        native = self.write(
            "native.json", json.dumps(dict(template, cells={"dist-3d/dist_c2c_a2a/f64//x/fftw/1": {"a": 1}}))
        )
        legacy = self.write(
            "legacy.json",
            json.dumps(dict(template, cells={"dist-3d/dist_mixed_c2c_r2r_a2a/f64//x/fftw/1": {"a": 2}})),
        )
        final = str(self.directory / "gates.json")
        self.reporter.compose_gates([native, legacy], order, final)
        merged = json.loads(pathlib.Path(final).read_text())
        self.assertEqual(list(merged), ["library_commit", "library_dirty", "observed_cpus", "cells"])
        self.assertEqual(
            list(merged["cells"]),
            ["dist-3d/dist_c2c_a2a/f64//x/fftw/1", "dist-3d/dist_mixed_c2c_r2r_a2a/f64//x/fftw/1"],
        )

    def test_gates_rejects_a_duplicate_cell(self):
        import json

        cell = {"dist-3d/dist_c2c_a2a/f64//x/fftw/1": {}}
        left = self.write("left.json", json.dumps({"library_commit": "abc", "cells": cell}))
        right = self.write("right.json", json.dumps({"library_commit": "abc", "cells": cell}))
        with self.assertRaises(SystemExit):
            self.reporter.compose_gates(
                [left, right], {"dist_c2c_a2a": 0}, str(self.directory / "gates.json")
            )

    def test_gates_rejects_a_metadata_mismatch(self):
        import json

        left = self.write("left.json", json.dumps({"library_commit": "abc", "observed_cpus": "0-3"}))
        right = self.write("right.json", json.dumps({"library_commit": "abc", "observed_cpus": "0-15"}))
        with self.assertRaises(SystemExit):
            self.reporter.compose_gates(
                [left, right], {"dist_c2c_a2a": 0}, str(self.directory / "gates.json")
            )


class SentinelTest(unittest.TestCase):
    def setUp(self):
        self.reporter = load_reporter()

    def test_one_sentinel_per_child_is_required(self):
        good = (
            "verified 7 distributed cell(s) across 4 MPI rank(s): "
            "all comparisons within tolerance\n"
        )
        self.assertEqual(self.reporter.report_stdout(good, "verify", 4), 7)
        with self.assertRaises(SystemExit):
            self.reporter.report_stdout("", "verify", 4)

    def test_a_rank_mismatch_is_rejected(self):
        good = (
            "verified 7 distributed cell(s) across 4 MPI rank(s): "
            "all comparisons within tolerance\n"
        )
        with self.assertRaises(SystemExit):
            self.reporter.report_stdout(good, "verify", 6)


if __name__ == "__main__":
    unittest.main()
