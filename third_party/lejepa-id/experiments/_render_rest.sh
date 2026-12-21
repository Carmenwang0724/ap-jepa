#!/bin/bash
cd "$(dirname "$0")"
export MUJOCO_GL=glfw
V=${PYTHON:-python3}
$V prerender.py ou --rho "0.95,0.95" --n_train 50000 --force
echo "DONE_9595"
$V prerender.py ou --rho "0.95,0.75" --n_train 50000 --force
echo "DONE_9575_ALL"
