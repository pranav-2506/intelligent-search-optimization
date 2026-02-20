# Intelligent Search & Optimization Engine for the Traveling Salesman Problem

This project implements and benchmarks multiple classical and modern search algorithms to solve the Traveling Salesman Problem (TSP).

## Overview

The Traveling Salesman Problem (TSP) is an NP-hard combinatorial optimization problem.

This project explores trade-offs between:

- Optimality
- Runtime efficiency
- Heuristic quality
- Randomized optimization

## Implemented Algorithms

### Greedy & Local Search
- Nearest Neighbor
- Nearest Neighbor with 2-Opt
- Repeated Random Nearest Neighbor (RRNN)

### Informed Search
- A* with Minimum Spanning Tree (MST) heuristic

### Stochastic Optimization
- Hill Climbing
- Simulated Annealing
- Genetic Algorithm

## Experimental Evaluation

- Runtime analysis (wall time & CPU time)
- Cost comparison vs optimal A* solutions
- Hyperparameter tuning
- Median performance across multiple trials
- Scaling behavior from small to moderate graph sizes

## Key Concepts Demonstrated

- Heuristic design (MST-based admissible heuristic)
- State representation for combinatorial search
- Trade-offs between optimality and computational cost
- Stochastic search techniques
- Evolutionary optimization strategies

## How to Run

Run from command line
