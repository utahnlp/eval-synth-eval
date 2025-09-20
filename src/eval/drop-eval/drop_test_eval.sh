#!/bin/bash

# SLURM configuration - modify as needed for your cluster
#SBATCH --job-name=drop_eval
#SBATCH --account=your_account
#SBATCH --partition=your_partition
#SBATCH --gres=gpu:a100:2
#SBATCH --mail-user=your_email@institution.edu
#SBATCH --mail-type=END,FAIL
#SBATCH --output=outputs-%j
#SBATCH --nodes=1
#SBATCH --mem=100GB
#SBATCH --ntasks=1
#SBATCH --time=6:00:00

# Set up CUDA environment
export LD_LIBRARY_PATH=/usr/local/cuda/lib64

# Set API keys - IMPORTANT: Set these in your environment, don't hardcode them
# export OPENAI_API_KEY="your_openai_api_key_here"

# Configure paths - modify for your setup
WORKDIR=/path/to/your/eval-synth-eval
OUTDIR=$WORKDIR/results/drop-results/llama3-3-70B/full-test/

# Activate your environment - modify path as needed
# source /path/to/your/venv/bin/activate
module load cuda/12.4.0

# Check GPU availability
nvidia-smi
python -c "import torch; torch.cuda.is_available()"
echo "SLURM JOB ID: $SLURM_JOBID"

# Create necessary directories
mkdir -p $HOME/huggingface_cache
mkdir -p $OUTDIR
export HF_HOME="$HOME/huggingface_cache"

# Run evaluation - update paths and tokens as needed
# export HUGGINGFACE_TOKEN="your_hf_token_here"
python drop_eval_tester.py \
    --test_file $WORKDIR/data/drop_dataset/labeled_drop_test.json \
    --output_dir $OUTDIR \
    --model_name llama3_3_70b \
    --model_type huggingface \
    --hk $HUGGINGFACE_TOKEN