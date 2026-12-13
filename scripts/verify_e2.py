"""Verify E2 numerical coverage without recording timings or changing the campaign pin."""

import csv
import itertools
from pathlib import Path
import subprocess
import sys
import tempfile

from record_gates import expand_families, load_suite, query_binary_identity

ROOT = Path(__file__).resolve().parents[1]
RETIRED = {
    f"dist_mixed_{pair}_{transport}"
    for pair in ("c2c_r2r", "c2c_r2r_inplace", "r2c_r2r")
    for transport in ("a2a", "p2p")
}


def verify_population(binary, suite, grid, ranks, pop, path):
    families = expand_families(suite, pop["groups"])
    axes = [families, grid["dtypes"], pop["n"], pop["batch"], grid["engines"]]
    cmd = [str(binary), "verify", "--regime", pop["regime"], "--threads", str(ranks), "--csv", str(path)]
    for flag, values in zip(("--family", "--dtype", "--n", "--batch", "--rows"), axes, strict=True):
        cmd.extend([flag, ",".join(map(str, values))])
    subprocess.run(["timeout", "-k", "5s", "240s", *cmd], check=True)
    expected = {}
    for family, dtype, shape, batch, row in itertools.product(*axes):
        skip = family in RETIRED or (row == "fftw" and family in {"local_transpose", "c2c_nd_inplace"})
        expected[family, dtype, shape, batch, row] = "skipped" if skip else "ok"
    with path.open(newline="") as stream:
        for rec in csv.DictReader(stream):
            shape = "x".join((rec["m"], rec["k"], rec["n"])) if rec["k"] else rec["m"]
            key = rec["family"], rec["dtype"], shape, int(rec["batch"]), rec["row"]
            if (rec["regime"] != pop["regime"] or int(rec["threads"]) != ranks or rec["order"]
                    or (not rec["k"] and rec["n"] != rec["m"])
                    or expected.pop(key, None) != rec["status"]
                    or (rec["status"] == "skipped" and not rec["note"].strip())):
                raise ValueError(f"Unexpected E2 result: {rec}")
    if expected:
        raise ValueError(f"Missing E2 results: {list(expected)[:3]}")


def main(binary):
    info = query_binary_identity(binary, allow_dirty=False, allow_nonrelease=False)
    if info.get("build_measured_api") != "tenferro-e2" or not info["fftw_available"]:
        sys.exit("Expected a clean E2 release build with both FFTW precisions")
    with tempfile.TemporaryDirectory() as tmp:
        for name in ("pencil-local", "pencil-distributed"):
            suite, _, _ = load_suite(ROOT, name)
            for grid in suite["runs"]:
                for ranks, pop in itertools.product(grid["threads"], grid["populations"]):
                    path = Path(tmp) / f"{pop['regime']}-{ranks}.csv"
                    verify_population(binary, suite, grid, ranks, pop, path)


if __name__ == "__main__":
    main(Path(sys.argv[1]).resolve())
