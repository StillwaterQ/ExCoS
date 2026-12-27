# ExCoS: An Efficient and Extensible Framework for Selecting Qubit Mapping Algorithms

ExCoS selects a mapper for minimum native depth or maximum expected fidelity. A new mapper joins the portfolio through its results on a compact set of reference circuits.

## Usage

With Python 3.12, install the dependencies from the repository root.

```sh
python -m pip install -r requirements.txt
```

This example selects a mapper for each objective on the first Fez test circuit.

```python
from src import data, excos, references

circuits, devices, records, pool, test = data.load("Fez")
day = min(devices)
device, runs = devices[day], records[day]
mappers = data.MAPPERS[:4]
features = excos.features(circuits, pool)
outcomes = excos.outcomes(circuits, runs, pool, mappers)
refs = references.select(pool, features, outcomes, 24)
train = [i for i in pool if i not in refs]
model = excos.fit(circuits, device, runs, train, refs, mappers)
prediction = excos.predict(model, circuits, device, runs, test[:1], refs, mappers)
depth, fidelity = excos.choose(prediction)[0]
print(mappers[depth], mappers[fidelity])
```

## Files

- [circuits](circuits/) contains OpenQASM circuits, including the 24 Fez and 42 Marrakesh references.
- [compiler_measurements.xlsx](results/compiler_measurements.xlsx) contains individual mapper runs and the qubit and coupler calibration snapshots.
- [selection_results.xlsx](results/selection_results.xlsx) contains mapper choices, hit counts and timings.
- [extended.json.gz](results/extended.json.gz) contains the device data, circuit splits, mapper runs and timings for the full Fez device and four 16-qubit topologies.
- [src](src/) implements ExCoS and the Quetschlich and He baselines.
