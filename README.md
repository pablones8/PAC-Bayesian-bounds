# A PAC-Bayesian approach to generalization for quantum models

This repository contains the implementation and numerical results for the experiments presented in the article "A PAC-Bayesian approach to generalization in quantum models", available on [arXiv](https://arxiv.org/pdf/2603.22964).

The code computes generalization errors of two quantum machine learning architectures for classifying ground states of a generalized cluster Hamiltonian into four distinct quantum phases:

- **QCNN** — Quantum Convolutional Neural Network: Operates on six data qubits. The first layer applies shared-parameter two-qubit unitaries, one dynamic block per qubit, and a pooling operation (controlled rotation followed by partial trace), reducing the register from six to three qubits. The second layer repeats the same structure: shared two-qubit unitaries, two dynamic blocks per qubit, and pooling of one qubit, reducing from three to two qubits. The final two qubits are measured to determine the label of the four-class classification task.
- **DPQC** — Dynamic Parameterized Quantum Circuit: Operates on four data qubits. The first layer applies one dynamic block per qubit followed by a convolution of parameterized two-qubit unitaries. The second layer applies two consecutive dynamic blocks per qubit. Two of the four qubits are measured to assign the class label.

Both models are trained to distinguish phases characterized by different regimes of the coupling parameters J₁ and J₂.

## Files

`DPQC.py` and `QCNN.py` implement and train the DPQC and QCNN architectures, respectively.

Each row in the three results files describes one training run. In the table, $N$ is the number of training points per run.

| Results file | Architecture | Training points ($N$) |
| --- | --- | ---: |
| `DPQC.csv` | DPQC | 8 |
| `QCNN.csv` | QCNN | 8 |
| `DPQC_N=25.csv` | DPQC | 25 |

The results report training accuracy (`accuracy_train`), training and test losses (`loss_train` and `loss_test`), and the absolute difference between those losses (`gen_error_loss`). They also record run identifiers, the regularization coefficient, model-specific complexity metrics, and the number of training points in each phase (`n_per_Phase`).

## Requirements

- Python 3.8+
- PennyLane (with default.qubit simulator)
- NumPy, SciPy, scikit-learn

