# SSDO: Sequential Source-Destination Optimization

## Overview

This repository contains the source code for the paper **"A Fast Solver-Free Algorithm for Traffic Engineering in Large-Scale Data Center Network"** `<mcreference link="https://arxiv.org/abs/2504.04027" index="0">`0 `</mcreference>`. This paper has been accepted by **USENIX NSDI 2026**.

### Description

SSDO (Sequential Source-Destination Optimization) is a novel sequential solver-free algorithm for traffic engineering (TE) in large-scale data center networks. Unlike existing algorithms that adopt parallel strategies, SSDO decomposes the traffic engineering problem into subproblems, each focused on adjusting the split ratios for a specific source-destination (SD) demand while keeping others fixed.

#### Key Features

- **Solver-Free**: No dependency on commercial solvers, addressing scalability issues
- **Sequential Optimization**: Decomposes complex TE problems into manageable subproblems
- **Balanced Binary Search Method (BBSM)**: Identifies optimal split ratios that minimize Maximum Link Utilization (MLU)
- **Dynamic Sequence Updates**: Adapts SD sequence based on real-time utilization for faster convergence

## Code Structure

```
.
├── Data/                         # Test data, each subfolder represents a network
├── TE_benchmarks/               # Benchmark implementations
│   ├── linear/                  # Linear programming based methods
│   │   ├── SSDO.py             # Main SSDO implementation
│   │   ├── LP.py               # Linear programming baseline
│   │   ├── LPTOP.py            # LP with topology optimization
│   │   ├── POP.py              # POP baseline implementation
│   │   └── linear_src/         # Source code for linear methods
│   └── dl/                     # Deep learning based methods
├── src/                        # Core source code
│   ├── config.py              # Configuration settings
│   ├── dl_model.py            # Deep learning models
│   ├── dote_*.py              # DOTE related implementations
│   └── utils.py               # Utility functions
├── requirements.txt           # Python dependencies
├── environment.yml           # Conda environment specification
└── README.md                # This file
```

## Getting Started

### Prerequisites

- Python 3.8 or higher
- [Miniconda](https://docs.anaconda.com/free/anaconda/install/index.html) or [Anaconda](https://docs.anaconda.com/free/anaconda/install/index.html) (if need Gurobi)

### Installation

1. **Set up Python environment**

   ```bash
   conda create --name ssdo python=3.9
   conda activate ssdo
   ```

2. **Install core dependencies**

   ```bash
   pip install -r requirements.txt
   ```

   **Note:** Uncomment Intel-specific packages in `requirements.txt` for better performance

3. **Optional: GPU support (for deep learning acceleration)**
   Install `torch`, `torch-scatter` and `torch-sparse`. When installing `torch`, `torch-scatter`, and `torch-sparse`, it is essential to choose versions that are compatible with your execution environment (CPU or GPU with a specific version of CUDA). You can follow the [official instructions](https://pytorch.org/get-started/previous-versions/) to download them.
4. **Install Gurobi Solver (for linear programming acceleration))**
   Download and install [Gurobi Solver](https://www.gurobi.com). Academic licenses are available [here](https://www.gurobi.com/academia/academic-program-and-licenses/).
   If you have academic licenses, you just need:

      ```
   conda config --add channels https://conda.anaconda.org/gurobi
   conda install gurobi
   ```

## Running SSDO

### Basic Usage

To run SSDO on a specific topology:

```bash
cd TE_benchmarks/linear
python3 SSDO.py --topo_name Facebook_pod_a --TE_solver SSDO --mode tense
```

### Command Line Arguments

- `--topo_name`: Network topology name (e.g., Facebook_tor_a)
- `--TE_solver`: Solver type (SSDO for our method)
- `--mode`: SSDO kind (Normal:formulation;Path-based formulation:sparse;)
- `--time_limit`: Time limit for optimization (optional)
- `--failure_num`: Count of failure link (optional)

## Evaluating Baselines

SSDO is compared against several state-of-the-art traffic engineering methods:

### Linear Programming Based Methods

```bash
cd TE_benchmarks/linear

# POP 
python3 POP.py --topo_name Facebook_pod_a --TE_solver POP

# Standard LP
python3 LP.py --topo_name Facebook_pod_a --TE_solver LP

# LP-top 
python3 LPTOP.py --topo_name Facebook_pod_a --TE_solver LPTOP
```

### Deep Learning Based Methods

#### DOTE-M

DOTE-M is a deep learning-based traffic engineering method that uses neural networks to predict optimal traffic routing solutions.

**Training Mode** (Train a new model):

```bash
cd TE_benchmarks/dl

# Train a new model on the specified topology
python3 dote_m.py --topo_name Facebook_pod_a --mode train --epochs 100 --batch_size 30
```

**Testing Mode** (Evaluate using pre-trained model):

```bash
cd TE_benchmarks/dl

# Test with default pre-trained model
python3 dote_m.py --topo_name Facebook_pod_a --mode test

```

#### Command Line Arguments for DOTE-M

- `--topo_name`: Network topology name (default: Facebook_pod_a)
- `--mode`: Operation mode - 'train' for training, 'test' for evaluation (default: test)
- `--epochs`: Number of training epochs (default: 1)
- `--batch_size`: Training batch size (default: 30)
- `--num_layer`: Number of neural network layers (default: 3)
- `--paths_file`: Path file name (default: tunnels.txt)

## Data Format

To test SSDO on your own datasets, organize your data as follows in the `Data/` folder:

```
Data/your_topology_name/
├── topo_name.json          # Network topology (nodes, edges, directed/undirected)
├── tunnels.txt             # Candidate paths for each source-destination pair
├── train/                  # Training demand matrices
│   ├── 1.hist             # Flattened demand matrix
│   └── 1.opt              # Optimal MLU for the demand matrix
└── test/                   # Testing demand matrices
    ├── 1.hist
    └── 1.opt
```

### File Formats

- **topo_name.json**: Network topology with nodes and edges information
- **tunnels.txt**: Candidate paths for each source-destination pair
- **\*.hist**: Flattened demand matrices (one per line)
- **\*.opt**: Optimal maximum link utilization for each demand matrix

## Extending the Framework

### Adding New TE Algorithms

- **Machine Learning based**: Add implementation to `src/` and test code to main directory
- **Linear Programming based**: Add implementation to `TE_benchmarks/linear/linear_src/` and test code to `TE_benchmarks/linear/`

### Customizing SSDO

The core SSDO algorithm can be found in `TE_benchmarks/linear/linear_src/linear_algorithm.py`.

## Citation

If you use SSDO in your research, please cite our paper:

```bibtex
@inproceedings{ssdo2026,
  title={A Fast Solver-Free Algorithm for Traffic Engineering in Large-Scale Data Center Network},
  author={[Author Names]},
  booktitle={23rd USENIX Symposium on Network Systems Design and Implementation (NSDI '26)},
  year={2026},
  address={Seattle, WA},
  url={https://arxiv.org/abs/2504.04027}
}
```

## License

This project is licensed under the MIT License - see the [LICENSE](LICENSE) file for details.

Copyright (c) 2025 YmMao-XJTU(SII)

## Contact

For questions or issues, please open an issue on this repository or contact the authors.
