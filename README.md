# ExCoS: An Efficient and Extensible Framework for Quantum Compiler Selection

This repository accompanies the ExCoS paper and contains its circuit datasets and experimental results. For a given logical circuit and target processor, ExCoS estimates how each candidate compiler will perform and selects one to minimize native circuit depth or maximize expected fidelity.

## How ExCoS selects a compiler

Each candidate compiler runs the same small set of reference circuits. These circuits vary in width, depth, and how qubits interact. For example, two circuits with the same gate count can differ in how often qubits change partners, which can alter the routing they require.

For a new input, ExCoS gives greater weight to a compiler’s measurements on references that resemble the input circuit. It estimates which candidates can finish within the time budget, then uses one of two TabM neural networks to refine the depth or fidelity estimate for each eligible compiler. The networks are shared across compilers, so a newly added compiler can be evaluated after its reference runs without retraining the predictors.

## Experiments

**Compiler selection on IBM Fez.** ExCoS, Quetschlich, and He each selected among SABRE, TKET, HAQA, and OLSQ2 on a seven-qubit region. The same 136 test circuits were evaluated under three calibrations. On the 70 circuits for which all four compilers and all three selectors met the deadline at every calibration, mean native depth across the three dates was 52.48 layers for ExCoS, 54.53 for Quetschlich, and 53.33 for He. On these same circuits, ExCoS improved mean expected fidelity by 0.50 percentage points over Quetschlich and 0.49 over He. Across all requests to maximize expected fidelity, ExCoS took 2.93 ms on average to select a compiler.

**New-compiler integration on IBM Marrakesh.** TB-OLSQ2 joined the four established compilers on a twelve-qubit region. With the same 42 reference runs available to each framework, cumulative integration took 4.48 minutes for ExCoS, 4.51 for Quetschlich, and 4.85 for He. When Quetschlich and He used all 1,830 training circuits for the incoming compiler, each required approximately 180 minutes. All five compilers finished within 15 seconds on 98 of the 240 tests. Using its original 42 measurements, ExCoS selected a compiler yielding the lowest depth on 76 of those 98 circuits and the highest expected fidelity on 37. These rates exceeded the corresponding averages for Quetschlich and He with full training data by 7.7 and 11.7 percentage points, respectively.

Native depth counts sequential layers of native gates. Expected fidelity is the product of the calibrated success probabilities of the native gates and final readouts. Selection accuracy credits tied optima and uses a joint 15-second budget for selection and compilation.

## Circuit datasets and results

The training circuits supply examples for fitting the predictors. The reference circuits characterize each compiler. The public test circuits come from MQT Bench and QASMBench.

| Circuit collection | Training | Reference | MQT Bench tests | QASMBench tests |
| --- | ---: | ---: | ---: | ---: |
| [IBM Fez](circuits/Fez/) | 1,527 | 24 | 117 | 19 |
| [IBM Marrakesh](circuits/Marrakesh/) | 1,830 | 42 | 216 | 24 |

- [Compiler measurements](results/compiler_measurements.xlsx) contains the individual compilation results and the hardware calibration data used to evaluate expected fidelity.
- [Selection results](results/selection_results.xlsx) records which compiler each framework chose, how often it attained or approached the optimum, and how long selection and integration took. It also compares selections made from weighted reference measurements alone with those refined by TabM.
