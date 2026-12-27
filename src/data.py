import re
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
MAPPERS = ["sabre", "tket", "haqa", "olsq2", "tb_olsq2"]


def read_circuit(path):
    path = Path(path)
    ops = []
    for line in path.read_text(encoding="utf-8-sig").splitlines():
        line = line.split("//")[0].strip()
        if not line or line.startswith(("OPENQASM", "include", "creg")):
            continue
        name, operands = line.split(maxsplit=1)
        wires = list(map(int, re.findall(r"\[(\d+)\]", operands)))
        if name == "qreg":
            n, = wires
            continue
        if name.startswith(("u(", "U(")):
            name = "u:" + name[2:-1].replace(",", ":")
        if name.split(":")[0] not in ("cx", "h", "x", "u"):
            raise ValueError(f"{path}: unknown gate {name}")
        ops.append([name, *wires])
    return {"id": path.stem, "n": n, "ops": ops}


def load(name):
    from openpyxl import load_workbook

    book = load_workbook(ROOT / "results/compiler_measurements.xlsx", read_only=True, data_only=True)
    devices, runs, circuits = {}, {}, {}
    dev, test = [], []
    for proc, day, physical, rz, sx, x, readout in book["Qubits"].iter_rows(min_row=2, values_only=True):
        if proc != name:
            continue
        device = devices.setdefault(day, dict(physical_ids=[], edges=[], edge_error={},
                                             oneq_error=[], readout_error=[]))
        device["physical_ids"].append(physical)
        device["n"] = len(device["physical_ids"])
        device["oneq_error"].append((sx + x) / 2)
        device["readout_error"].append(readout)
        runs.setdefault(day, {})
    for proc, day, a, b, error in book["Couplers"].iter_rows(min_row=2, values_only=True):
        if proc != name:
            continue
        d = devices[day]
        i, j = map(d["physical_ids"].index, (a, b))
        d["edges"].append([i, j])
        d["edge_error"][f"{i}-{j}"] = error
    for row in book[name].iter_rows(min_row=2, values_only=True):
        day, split, cid, mapper, status, runtime, depth, fidelity, loss, cx, two, single, readout, peak, used = row
        if cid not in circuits:
            circuits[cid] = read_circuit(ROOT / "circuits" / name / split / f"{cid}.qasm")
            (test if split == "test" else dev).append(cid)
        run = runs[day][mapper, cid] = dict(status=status, wall_seconds=runtime)
        if status == "ok":
            run["metrics"] = dict(depth=depth, esp=fidelity, loss=loss, cx_equivalent=cx,
                                  native_loss=dict(coupler=two, single=single, readout=readout),
                                  busiest=peak, used=used, verified=True)
    book.close()
    return circuits, devices, runs, dev, test
