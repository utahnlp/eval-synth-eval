#!/bin/bash

#SBATCH --job-name=condaqa_llama33_multi_runs
#SBATCH --account marasovic-gpu-np
#SBATCH --partition marasovic-gpu-np
#SBATCH --gres=gpu:a100:2
#SBATCH --requeue
#SBATCH --mail-user=u1380656@utah.edu
#SBATCH --mail-type=FAIL,END
#SBATCH --output=outputs-%j
#SBATCH --nodes=1
#SBATCH --mem=245GB
#SBATCH --ntasks=1
#SBATCH --time=4:00:00

export LD_LIBRARY_PATH=/usr/local/cuda/lib64
export OPENAI_API_KEY="$(cat /uufs/chpc.utah.edu/common/home/u1380656/open-ai-key-new.txt)"

WORKDIR=/scratch/general/vast/$USER/CondaQA_Private
cd $WORKDIR/src/eval

source /uufs/chpc.utah.edu/common/home/u1380656/.venv/bin/activate
module load cuda/12.4.0

nvidia-smi
python -c "import torch; torch.cuda.is_available()"
echo "SLURM JOB ID: $SLURM_JOBID"

mkdir -p /scratch/general/vast/$USER/huggingface_cache
export HF_HOME="/scratch/general/vast/$USER/huggingface_cache"

# Function to run evaluation for a specific dataset and run number
run_evaluation() {
    local dataset=$1
    local run_num=$2
    local model_name="meta-llama/Llama-3.3-70B-Instruct"

    echo "==================================================================================="
    echo "Starting Run $run_num for $dataset dataset"
    echo "Timestamp: $(date)"
    echo "==================================================================================="

    local base_outdir=$WORKDIR/src/eval/chat-eval/llama33-run$run_num
    local outdir=$base_outdir/$dataset

    mkdir -p $outdir

    # Determine the test file based on dataset type
    if [ "$dataset" = "og_edits_og_qs" ]; then
        local test_file=$WORKDIR/data/final_condaqa_labeled/og_edits_og_qs_full.json
    else
        local test_file=$WORKDIR/data/final_condaqa_labeled/gen_edits_gen_qs_full.json
    fi

    echo "Running: python condaqa_eval.py --test_file $test_file --output_dir $outdir --model_name $model_name --model_type huggingface"

    # Run the evaluation
    python condaqa_eval.py \
        --test_file $test_file \
        --output_dir $outdir \
        --model_name $model_name \
        --model_type huggingface \
        --hk "$(cat /uufs/chpc.utah.edu/common/home/u1380656/huggingface_key.txt)"\
        --temperature 0.1 \
        --max_tokens 16

    local exit_code=$?

    if [ $exit_code -eq 0 ]; then
        echo "✓ Run $run_num for $dataset completed successfully"
        echo "Output saved to: $outdir"
        ls -la $outdir
    else
        echo "✗ Run $run_num for $dataset failed with exit code $exit_code"
    fi

    echo "==================================================================================="
    echo ""
}

# Main execution
echo "Starting multiple meta-llama/Llama-3.3-70B-Instruct evaluation runs"
echo "Total runs planned: 5"
echo "Datasets: og_edits_og_qs (human), gen_edits_gen_qs (generated)"
echo "Model: meta-llama/Llama-3.3-70B-Instruct"
echo "Start time: $(date)"
echo ""

# Run 5 evaluations for each dataset type
for run in {1..5}; do
    echo "###############################################################################"
    echo "STARTING RUN $run of 5"
    echo "###############################################################################"

    # Run human data evaluation
    run_evaluation "og_edits_og_qs" $run

    # Wait a bit between runs to avoid potential memory issues
    echo "Waiting 30 seconds before next dataset..."
    sleep 30

    # Run generated data evaluation
    run_evaluation "gen_edits_gen_qs" $run

    # Wait between full runs
    if [ $run -lt 5 ]; then
        echo "Waiting 60 seconds before next run..."
        sleep 60
    fi
done

echo ""
echo "###############################################################################"
echo "ALL RUNS COMPLETED"
echo "End time: $(date)"
echo "###############################################################################"

# Summary of created directories
echo ""
echo "Summary of created output directories:"
for run in {1..5}; do
    echo "Run $run:"
    echo "  Human data: $WORKDIR/src/eval/chat-eval/llama33-run$run/og_edits_og_qs"
    echo "  Generated data: $WORKDIR/src/eval/chat-eval/llama33-run$run/gen_edits_gen_qs"
done

echo ""
echo "To run mixed-effects analysis, use:"
echo "python src/eval/mixed_effects_consistency_tests.py llama33 5"
echo ""
echo "To run independent t-test analysis, use:"
echo "python src/eval/paired_consistency_tests.py llama33 5"