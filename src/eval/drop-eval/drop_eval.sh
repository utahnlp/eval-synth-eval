#!/bin/bash

#SBATCH --job-name=drop_eval
#SBATCH --account marasovic-gpu-np
#SBATCH --partition marasovic-gpu-np
#SBATCH --gres=gpu:a100:2
#SBATCH --mail-user=u1380656@utah.edu
#SBATCH --mail-type=END,FAIL
#SBATCH -o outputs/outputs-%j
#SBATCH --nodes=1
#SBATCH --mem=200GB
#SBATCH --ntasks=1 
#SBATCH --time=4:00:00

export LD_LIBRARY_PATH=/usr/local/cuda/lib64
export OPENAI_API_KEY="$(cat /uufs/chpc.utah.edu/common/home/u1380656/open-ai-key.txt)"

WORKDIR=/scratch/general/vast/$USER/CondaQA_Private
OUTDIR=$WORKDIR/src/eval/drop-results/chat/llama/gen/
source $WORKDIR/.venv/bin/activate

nvidia-smi
python -c "import torch; torch.cuda.is_available()"
echo "SLURM JOB ID: $SLURM_JOBID"

mkdir -p /scratch/general/vast/$USER/huggingface_cache
export HF_HOME="/scratch/general/vast/$USER/huggingface_cache"

python drop_eval.py --test_file $WORKDIR/data/gen_datasets_drop/complete_qa_data_drop.json --output_dir $OUTDIR --model_name llama3_3_70b --model_type huggingface
