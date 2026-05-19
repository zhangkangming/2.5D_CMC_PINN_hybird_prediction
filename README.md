# 2.5D CMC PINN Hybrid Prediction

This repository contains Python code for 2.5D CMC thermal and thermo-mechanical PINN prediction experiments.

## Project Structure

- `Dataloader/`: dataset loading and preprocessing utilities
- `Net/`: neural network modules
- `physics_constraint*/`: physics constraint implementations
- `train/`, `train_separate/`: training scripts
- `pred_*.py`, `prediction.py`: prediction scripts
- `material_region1/`, `material_region2/`: material data tables

Training logs, model checkpoints, Python caches, and generated prediction outputs are ignored by Git.
