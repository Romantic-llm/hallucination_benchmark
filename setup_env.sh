#!/bin/bash

# Define environment name
ENV_NAME="pipeline_env"
PYTHON_VERSION="3.10"

# Check if conda is installed
if ! command -v conda &> /dev/null; then
    echo "Error: conda is not installed or not in PATH."
    echo "Please install Anaconda or Miniconda first."
    exit 1
fi

echo "Checking conda environment: $ENV_NAME..."

# Check if environment exists
if conda info --envs | grep -q "^$ENV_NAME "; then
    echo "Environment $ENV_NAME already exists."
else
    echo "Creating conda environment $ENV_NAME with Python $PYTHON_VERSION..."
    conda create -n $ENV_NAME python=$PYTHON_VERSION -y
fi

# Activate environment
# This is necessary to activate conda in a script
source "$(conda info --base)/etc/profile.d/conda.sh"
conda activate $ENV_NAME

echo "Installing/Updating dependencies..."
if [ -f "requirements.txt" ]; then
    pip install -r requirements.txt
else
    echo "requirements.txt not found. Installing default packages..."
    pip install requests gurobipy openai orjson
fi

echo "------------------------------------------------"
echo "Setup complete!"
echo "To activate the environment, run:"
echo "    conda activate $ENV_NAME"
echo "------------------------------------------------"
