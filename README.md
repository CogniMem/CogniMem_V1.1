# CogniMem V1.1

**CogniMem** is a biologically-inspired neuromorphic computing framework that bridges physical memristive hardware measurements with spiking neural network (SNN) training. Developed at the **Indian Institute of Science Education and Research Thiruvananthapuram (IISER TVM)**, Kerala, India, CogniMem enables device-specific, hardware-aware learning by deriving synaptic plasticity rules directly from real conductance measurements of memristive synaptic devices.

> Copyright of the model is maintained by the developers.
>
> **If you use this code, data, or algorithm in your research or project, please cite our work:**

J. Dash, S. Sathyanarayana, M. Sahad E, S. Bej, and B. C. Das, “ Sustainable All-Inorganic Double Perovskite Memristors Enabling Synaptic Learning and Cognitive Emulation.” Small (2026): e11750. [https://doi.org/10.1002/smll.202511750]

M. Sahad E, S. Bej, B. C. Das, Side-Gated Iontronic Memtransistor: A Fast and Energy-Efficient Neuromorphic Building Block. Small 2025, 21, 2408175. [https://doi.org/10.1002/smll.202408175]

P. Saha, S. Bej, and B. C. Das, “ Analog Synaptic Plasticity in 2D Layered Material Iontronic Memtransistors for Brain-Inspired Computing.” Advanced Science (2026): e77150. [https://doi.org/10.1002/advs.77150]

---

## Table of Contents

- [Overview](#overview)
- [Key Concepts](#key-concepts)
- [Repository Structure](#repository-structure)
- [Requirements](#requirements)
- [How to Run](#how-to-run)
- [Model Architecture](#model-architecture)
- [Loss Function](#loss-function)
- [Contributors](#contributors)

---

## Overview

CogniMem V1.1 implements a **Hybrid Spiking Neural Network (SNN)** for image classification on the MNIST dataset. What distinguishes CogniMem from conventional deep learning frameworks is its grounding in neuromorphic hardware:

- Synaptic plasticity is derived from **real memristive device measurements** rather than hand-crafted mathematical rules.
- The learning signal is a novel **Windowed Spline-Modulated Van Rossum Loss** — a biologically plausible, computationally efficient spike-train loss function shaped by **Spike-Timing Dependent Plasticity (STDP)**.
- The SNN uses **rate coding**, **leaky integration**, **surrogate gradients**, and **soft lateral inhibition** to process temporally encoded inputs.

The overall pipeline is:

```
Memristor Measurements → STDP Curve → Spline Kernel → Van Rossum Loss → SNN Training → MNIST Classification
```

---

## Key Concepts

### Memristive Device Data & STDP

The file `data_pot_dep_CNN-300_pot_dep_2V_1s_-2V_1s_-1V_200ms-pulse no.xlsx` contains 600 conductance measurements from a physical memristive synaptic device — 300 for **Long-Term Potentiation (LTP)** and 300 for **Long-Term Depression (LTD)**.

From these measurements, the relative conductance change is computed:

$$\frac{\Delta G}{G_0} = \frac{G_{t+1} - G_t}{G_t + \varepsilon}$$

These values are mapped to spike timing differences $\Delta t$ and fitted with **cubic splines** to produce a smooth, empirical STDP learning window — one for potentiation ($\Delta t > 0$) and one for depression ($\Delta t < 0$).

### Rate Coding

Static MNIST images are converted into binary spike trains over $T$ discrete time steps using Bernoulli sampling:

$$S_{bdt} \sim \text{Bernoulli}(x_{bd})$$

This ensures that higher pixel intensities produce denser spike trains, preserving input magnitude in a temporal binary representation.

### Spiking Dense Layer

The core layer uses a **factored weight scheme**: the synaptic weight matrix $W$ is the product of a pre-synaptic projection $W_\text{pre} \in \mathbb{R}^{T \times D_\text{in}}$ and a post-synaptic projection $W_\text{post} \in \mathbb{R}^{D_\text{out} \times T}$:

$$W = W_\text{post} \cdot W_\text{pre}$$

At each time step, membrane potentials are updated via leaky integration:

$$V^{(t)} = \alpha V^{(t-1)} + X_t \cdot W^\top$$

Spikes are emitted when the membrane potential crosses a threshold $\theta$, with a **cubic surrogate gradient** enabling backpropagation through the non-differentiable spike function. After spiking, the membrane potential is reset.

**Soft lateral inhibition** is also applied to suppress co-activation:

$$V \leftarrow \text{ReLU}(V - \lambda \cdot \bar{V})$$

---

## Repository Structure

```
CogniMem_V1.1/
│
├── README.md                          # This file
│
├── TensorFlow/
│   ├── README.md                      # TensorFlow module description
│   └── SNN_with_device_specific_supervised_gradient_descent.ipynb
│                                      # Main notebook: full pipeline from device data to MNIST classification
│
└── Potentiation_Depression_Data/
    ├── README.md                      # Description of STDP modeling methodology
    └── data_pot_dep_CNN-300_pot_dep_2V_1s_-2V_1s_-1V_200ms-pulse no.xlsx
                                       # Raw memristive device conductance measurements
```

---

## Requirements

The notebook runs on **Python 3.8+**. Install dependencies with:

```bash
pip install tensorflow numpy pandas scipy matplotlib seaborn scikit-learn tqdm openpyxl
```

| Package | Purpose |
|---|---|
| `tensorflow` | SNN model, training, gradients |
| `numpy` | Numerical computations |
| `pandas` | Loading device measurement data |
| `scipy` | Cubic spline fitting for STDP curve |
| `matplotlib` / `seaborn` | Plotting STDP curves, confusion matrices |
| `scikit-learn` | Accuracy and confusion matrix evaluation |
| `tqdm` | Training progress bars |
| `openpyxl` | Reading the `.xlsx` device data file |

---

## How to Run

### 1. Clone or download the repository

```bash
git clone <repository-url>
cd CogniMem_V1.1
```

### 2. Place the data file

Ensure the device data file is in the same directory as the notebook:

```
TensorFlow/
└── data_pot_dep_CNN-300_pot_dep_2V_1s_-2V_1s_-1V_200ms-pulse no.xlsx
```

> **Note:** The notebook reads this file using a relative path. Copy the `.xlsx` from `Potentiation_Depression_Data/` into the `TensorFlow/` folder, or update the path in the notebook.

### 3. Launch the notebook

```bash
cd TensorFlow
jupyter notebook SNN_with_device_specific_supervised_gradient_descent.ipynb
```

### 4. Run cells in order

The notebook is structured as follows:

| Section | Description |
|---|---|
| **Importing device data** | Loads the memristive conductance measurements |
| **STDP curve derivation** | Computes $\Delta G / G_0$ and maps to $\Delta t$ |
| **Spline fitting** | Fits separate cubic splines for LTP and LTD regimes |
| **MNIST data import** | Loads and normalises the MNIST dataset |
| **Rate coding** | Converts images and labels to spike trains |
| **SNN model** | Builds the `SpikingDense` model |
| **Loss function** | Defines the Windowed Spline-Modulated Van Rossum Loss |
| **Training** | Trains the SNN with device-specific loss |
| **Validation** | Attaches a classification head and evaluates on test data |

### 5. Key hyperparameters (configurable in the notebook)

| Parameter | Default | Description |
|---|---|---|
| `num_timesteps` | `10` | Number of SNN simulation time steps |
| `threshold` | `0.5` | Spike firing threshold $\theta$ |
| `decay` | `0.95` | Membrane potential leak factor $\alpha$ |
| `inhibition_strength` | `0.2` | Lateral inhibition coefficient $\lambda$ |
| `max_dt` | `5` | STDP kernel window half-width |
| `epochs` | `3` (SNN) / `10` (classifier) | Training epochs |
| `batch_size` | `32` (SNN) / `16` (classifier) | Batch size |
| `learning_rate` | `0.001` | Adam optimiser learning rate |

---

## Model Architecture

```
Input: (batch, 784, T)  ← rate-coded MNIST spike trains
         │
   ┌─────▼──────┐
   │ SpikingDense│  Factored weights (W_pre, W_post)
   │  784 units  │  Leaky integration + lateral inhibition
   │             │  Spike + reset + cubic surrogate gradient
   └─────┬───────┘
         │
Output: (batch, 784, T)  ← spike activity map
```

After SNN pre-training, the model is **frozen** and a classification head is appended:

```
Frozen SNN output
       │
   Flatten
       │
  Dense(256, ReLU)
       │
  Dense(10, Softmax)
       │
  Predicted class (0–9)
```

---

## Loss Function

### Windowed Spline-Modulated Van Rossum Loss

This is the core innovation of CogniMem. Rather than comparing spike trains directly, predicted and ground-truth spike trains are each **convolved with a biologically derived STDP kernel** $\kappa_w(\Delta t)$ constructed from the spline-fitted device measurements. The loss is then the MSE between the filtered traces:

$$\mathcal{L} = \frac{1}{BDT} \sum_{b,i,t} \left(\tilde{Y}_\text{true}[b,i,t] - \tilde{Y}_\text{pred}[b,i,t]\right)^2$$

**Key advantages:**
- **Biologically plausible** — shaped directly by real hardware STDP measurements
- **Temporally local** — only spikes within $\pm\Delta_\text{max}$ time steps interact, giving $O(T \cdot \Delta_\text{max})$ complexity
- **Differentiable** — spline kernels support gradient-based optimisation
- **Neuromorphic-friendly** — designed with on-chip deployment considerations in mind

---

## Contributors

The CogniMem framework was developed by the following researchers at **IISER TVM**:

1. Dr. Saptarshi Bej
2. Dr. Bikas C Das
3. Mr. Muhammed Sahad E
4. Mr. Jnanaprakash Dash
5. Mr. Puranjay Saha
