# Neural Algorithmic Reasoning: Learning Shortest Paths

This project explores the ability of neural networks to learn and approximate
classical graph algorithms. In particular, a neural model is trained to predict
shortest-path distances in weighted graphs and compared against the exact
Dijkstra algorithm.

The goal of the project is not only performance, but also understanding the
limits of neural approximation and generalization when applied to structured,
discrete algorithms.

---

## Problem Description

Shortest-path computation is a fundamental problem in graph theory with
applications in networking, routing, and optimization. Classical algorithms
such as Dijkstra compute exact solutions through iterative and discrete
procedures.

This project investigates whether a neural network can learn to approximate
shortest-path distances directly from data, and how well such a model
generalizes beyond its training distribution.

---

## Algorithmic Baseline

- **Algorithm:** Dijkstra
- **Representation:** Adjacency matrix with positive edge weights
- **Output:** Vector of shortest-path distances from a source node

The exact Dijkstra implementation is used as ground truth for supervision and
evaluation.

---

## Methodology

### Data Generation
- Random weighted graphs are automatically generated
- Graph connectivity is enforced to ensure well-defined shortest paths
- A random source node is selected for each graph
- Ground-truth distances are computed using Dijkstra

### Neural Model
- Feed-forward Multi-Layer Perceptron (MLP)
- Input:
  - Flattened adjacency matrix
  - One-hot encoding of the source node
- Output:
  - Predicted shortest-path distances to all nodes

### Training
- Supervised learning using Mean Squared Error (MSE)
- Optimizer: Adam
- Trained on graphs with a fixed number of nodes (N = 5)

---

## Experimental Results

### Training Performance
The neural model successfully reduces training loss, indicating that it learns
statistical regularities of shortest-path distances within the training
distribution.

However, the loss does not converge to zero, reflecting the difficulty of
exactly emulating a discrete, iterative algorithm with a continuous feed-forward
model.

---

### Generalization Analysis

A key experiment evaluates generalization:

- **Training graphs:** 5 nodes
- **Evaluation graphs:** 7 nodes

While Dijkstra generalizes perfectly to larger graphs, the neural model exhibits
a significant increase in error:

Mean MSE on larger graphs ≈ 218


This demonstrates that the model fails to extrapolate algorithmic structure to
larger problem sizes.

---

## Discussion

The results highlight an important limitation of feed-forward neural networks:

- The model learns correlations present in the training data
- It does not learn the underlying algorithmic procedure
- Structural generalization across graph sizes is not achieved

This behavior is consistent with findings in neural algorithmic reasoning
research and emphasizes the distinction between approximation and true
algorithmic execution.

---

## Repository Structure

neural-algorithmic-reasoning/
│
├── data/
│ ├── generate_graphs.py
│ └── dataset.py
│
├── algorithms/
│ └── dijkstra.py
│
├── src/
│ ├── models.py
│ ├── train.py
│ └── evaluate.py
│
├── results/
│
├── notebooks/
│
├── requirements.txt
└── README.md


---

## Reproducibility

To reproduce the experiments:

```bash
pip install -r requirements.txt
python -m data.generate_graphs
python -m src.train
python -m src.evaluate

Technologies Used

Python

PyTorch

NumPy

Graph Algorithms

Git & GitHub

Conclusions

This project demonstrates that while neural networks can approximate the output
of classical algorithms within a fixed distribution, they struggle to generalize
algorithmic structure beyond the training regime.

The work provides practical insight into the limits of neural reasoning and
motivates the use of architectures explicitly designed for structured
computation, such as Graph Neural Networks.

Author

Carlos Navarro
M.Sc. Artificial Intelligence
Polytechnic University of Madrid