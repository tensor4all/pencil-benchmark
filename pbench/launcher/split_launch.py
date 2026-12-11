"""Composes one distributed `pbench` result out of two MPI launches.

`pbench-launch` embeds this program: a run whose `fftw` row spans the legacy native families
(`dist_mixed_*`) and the unified ones cannot be one process, because `E0`/`E1` allow one kind
of native FFT plan per process. Each group is its own `mpiexec` child, and the caller still
sees one CSV with its affinity sidecar, or one gates JSON.

Each child writes a private file beside the requested one, and the composed result is
renamed into place only after both children succeeded.
"""

import argparse
import csv
import json
import os
import re
import subprocess
import sys

#: The family prefix `pbench-launch` keeps on the legacy native FFTW route.
LEGACY_PREFIX = "dist_mixed_"

#: The `verify` success sentinel, kept in the launcher's own output.
SENTINEL = (
    "verified {cells} distributed cell(s) across {ranks} MPI rank(s): "
    "all comparisons within tolerance"
)
SENTINEL_RE = re.compile(
    r"^verified (\d+) distributed cell\(s\) across (\d+) MPI rank\(s\): "
    r"all comparisons within tolerance$"
)


def split_csv(text):
    return [part.strip() for part in text.split(",") if part.strip()]


def legacy_native(family):
    return family.startswith(LEGACY_PREFIX)


def flag_values(argv, flag):
    """Every value given for `flag`, in order. `pbench` keeps the last one."""
    values = []
    for index, token in enumerate(argv):
        if token == flag and index + 1 < len(argv):
            values.append(argv[index + 1])
    return values


def with_family(argv, families):
    """The child argv, with `--family` narrowed to `families` and nothing else changed."""
    child = []
    for index, token in enumerate(argv):
        if token == "--family":
            child.extend([token, ",".join(families)])
            continue
        if index > 0 and argv[index - 1] == "--family":
            continue
        child.append(token)
    return child


def with_output(argv, flag, path):
    """The child argv, with the `flag` output redirected to `path`."""
    if not flag_values(argv, flag):
        return argv
    child = []
    for index, token in enumerate(argv):
        if token == flag:
            child.extend([token, path])
            continue
        if index > 0 and argv[index - 1] == flag:
            continue
        child.append(token)
    return child


def private_path(final_path, group):
    """A private temp beside `final_path`, so the rename stays on one filesystem."""
    directory = os.path.dirname(os.path.abspath(final_path))
    return os.path.join(
        directory, ".tmp.{}.{}-{}".format(os.path.basename(final_path), group, os.getpid())
    )


def family_order(argv):
    """The caller's `--family` positions, which fix the composed order."""
    families = []
    for value in flag_values(argv, "--family"):
        families = split_csv(value)
    return {family: index for index, family in enumerate(families)}


def run_child(pbench, ranks, argv):
    """One MPI launch. `argv` is passed as a list, never through a shell."""
    command = [
        "mpiexec",
        "--oversubscribe",
        "--bind-to",
        "none",
        "-n",
        str(ranks),
        pbench,
    ] + argv
    return subprocess.run(
        command,
        stdin=subprocess.DEVNULL,
        stdout=subprocess.PIPE,
        stderr=None,
        text=True,
        check=False,
    )


def report_stdout(child_stdout, subcmd, ranks):
    """Keeps one `verify` sentinel; forwards anything else unchanged."""
    if subcmd != "verify":
        if child_stdout:
            sys.stdout.write(child_stdout)
        return
    matches = SENTINEL_RE.findall(child_stdout)
    if len(matches) != 1:
        raise SystemExit(
            "ERROR: a verify child did not print its success sentinel; refusing a result"
        )
    cells, child_ranks = matches[0]
    if int(child_ranks) != ranks:
        raise SystemExit(
            "ERROR: a verify child ran {} rank(s), not {}".format(child_ranks, ranks)
        )
    return int(cells)


def read_csv_parts(path):
    """The header and the (family, raw line) rows of one child's CSV."""
    with open(path, newline="", encoding="utf-8") as handle:
        text = handle.read()
    lines = text.splitlines()
    if not lines:
        raise SystemExit("ERROR: {} is empty".format(path))
    header, rows = lines[0], lines[1:]
    keyed = []
    for line in rows:
        fields = next(csv.reader([line]))
        if len(fields) < 2:
            raise SystemExit("ERROR: {} has a row without a family column".format(path))
        keyed.append((fields[1], line))
    return header, keyed


def compose_csv(parts, order):
    """The composed CSV text. Publishes nothing, so a rejection leaves no result behind."""
    headers = {header for header, _ in parts}
    if len(headers) != 1:
        raise SystemExit("ERROR: the child CSVs disagree on their header")
    keyed = [row for _, rows in parts for row in rows]
    unknown = [family for family, _ in keyed if family not in order]
    if unknown:
        raise SystemExit(
            "ERROR: the child CSVs report families outside --family: {}".format(
                sorted(set(unknown))
            )
        )
    keyed.sort(key=lambda row: order[row[0]])
    body = "".join(line + "\n" for _, line in keyed)
    return headers.pop() + "\n" + body


def compose_affinity(left, right):
    """The shared affinity sidecar text, or a refusal when the children disagree."""
    with open(left, encoding="utf-8") as handle:
        first = handle.read()
    with open(right, encoding="utf-8") as handle:
        second = handle.read()
    if first != second:
        raise SystemExit(
            "ERROR: the child affinity sidecars disagree:\n--- first ---\n{}\n--- second ---\n{}".format(
                first, second
            )
        )
    return first


def compose_gates(paths, order, final_path):
    merged = None
    cells = {}
    for path in paths:
        with open(path, encoding="utf-8") as handle:
            payload = json.load(handle)
        metadata = {key: value for key, value in payload.items() if key != "cells"}
        if merged is None:
            merged = metadata
        elif merged != metadata:
            raise SystemExit(
                "ERROR: the child gates JSON metadata disagrees: {} != {}".format(
                    merged, metadata
                )
            )
        for key in payload.get("cells", {}):
            family = key.split("/")[1] if "/" in key else key
            if family not in order:
                raise SystemExit(
                    "ERROR: a child gates cell is outside --family: {}".format(key)
                )
            if key in cells:
                raise SystemExit(
                    "ERROR: both children report the gates cell {}".format(key)
                )
            cells[key] = (order[family], payload["cells"][key])
    merged = dict(merged or {})
    merged["cells"] = {
        key: value for key, (_, value) in sorted(cells.items(), key=lambda item: item[1][0])
    }
    write_atomically(final_path, json.dumps(merged, indent=2) + "\n")


def write_atomically(path, text):
    temporary = private_path(path, "compose")
    with open(temporary, "w", encoding="utf-8", newline="") as handle:
        handle.write(text)
    os.replace(temporary, path)


def main():
    parser = argparse.ArgumentParser(add_help=False)
    parser.add_argument("--pbench", required=True)
    parser.add_argument("--ranks", required=True, type=int)
    parser.add_argument("rest", nargs=argparse.REMAINDER)
    parsed = parser.parse_args()
    argv = parsed.rest[1:] if parsed.rest[:1] == ["--"] else parsed.rest
    if not argv:
        raise SystemExit("ERROR: no pbench arguments")
    subcmd = argv[0]

    families = []
    for value in flag_values(argv, "--family"):
        families = split_csv(value)
    legacy = [family for family in families if legacy_native(family)]
    unified = [family for family in families if not legacy_native(family)]
    if not legacy or not unified:
        raise SystemExit("ERROR: the launcher asked for a split of a single-group list")

    out_flag = "--out" if subcmd == "gates" else "--csv"
    final_out = (flag_values(argv, out_flag) or [None])[-1]
    order = family_order(argv)
    if set(order) != set(families):
        raise SystemExit("ERROR: --family is not a single list")

    groups = [("native", unified), ("legacy", legacy)]
    children = []
    for name, group_families in groups:
        child = with_family(argv, group_families)
        if final_out is not None:
            child = with_output(child, out_flag, private_path(final_out, name))
        children.append((name, child, private_path(final_out, name) if final_out else None))

    results = []
    try:
        for name, child, _ in children:
            results.append((name, run_child(parsed.pbench, parsed.ranks, child)))
        for name, result in results:
            if result.returncode != 0:
                raise SystemExit(
                    "ERROR: the {} launch exited {}; no result was composed".format(
                        name, result.returncode
                    )
                )
        reported = [
            report_stdout(result.stdout, subcmd, parsed.ranks) for _, result in results
        ]

        if final_out is not None:
            paths = [path for _, _, path in children]
            if subcmd == "gates":
                compose_gates(paths, order, final_out)
            else:
                # ponytail: compose and validate both outputs in memory first, then
                # publish the affinity sidecar and the CSV last, so a rejected run
                # never overwrites the caller's previous final CSV.
                text = compose_csv([read_csv_parts(path) for path in paths], order)
                affinity = compose_affinity(
                    paths[0] + ".affinity", paths[1] + ".affinity"
                )
                write_atomically(final_out + ".affinity", affinity)
                write_atomically(final_out, text)
                for path in paths:
                    os.remove(path)
                    os.remove(path + ".affinity")

        if subcmd == "verify":
            print(SENTINEL.format(cells=sum(reported), ranks=parsed.ranks))
    finally:
        for _, _, path in children:
            if path is None:
                continue
            for leftover in (path, path + ".affinity"):
                try:
                    os.remove(leftover)
                except FileNotFoundError:
                    pass


if __name__ == "__main__":
    main()
