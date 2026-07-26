#!/bin/bash
cd /Users/Admin/JEPA/lejepa-id/upstream/experiments
export MUJOCO_GL=glfw
V=/Users/Admin/JEPA/lejepa-id/.venv/bin/python
$V prerender.py ou --rho "0.95,0.95" --n_train 50000 --force
echo "DONE_9595"
$V prerender.py ou --rho "0.95,0.75" --n_train 50000 --force
echo "DONE_9575_ALL"
