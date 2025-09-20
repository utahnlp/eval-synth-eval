#!/bin/bash

#SBATCH --job-name=drop_gemini_multi_runs
#SBATCH --account soc-gpu-np
#SBATCH --partition soc-gpu-np
#SBATCH --gres=gpu:1
#SBATCH --requeue
#SBATCH --mail-user=u1380656@utah.edu
#SBATCH --mail-type=FAIL,END
#SBATCH --output=outputs-%j
#SBATCH --nodes=1
#SBATCH --mem=245GB
#SBATCH --ntasks=1
#SBATCH --time=1:00:00

export LD_LIBRARY_PATH=/usr/local/cuda/lib64
export OPENAI_API_KEY="$(cat /uufs/chpc.utah.edu/common/home/u1380656/open-ai-key-new.txt)"
export GEMINI_API_KEY="$(cat /uufs/chpc.utah.edu/common/home/u1380656/gemini_key.txt)"

WORKDIR=/scratch/general/vast/$USER/CondaQA_Private
cd $WORKDIR/src/eval/drop-eval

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
    local model_name="gemini-2.5-flash"

    echo "==================================================================================="
    echo "Starting Run $run_num for $dataset dataset"
    echo "Timestamp: $(date)"
    echo "==================================================================================="

    local base_outdir=$WORKDIR/src/eval/drop-results/chat/gemini-run$run_num
    local outdir=$base_outdir/$dataset

    mkdir -p $outdir

    # Determine the test file based on dataset type
    if [ "$dataset" = "original" ]; then
        local test_file=$WORKDIR/data/gen_datasets_drop/complete_qa_ogdata_drop.json
    else
        local test_file=$WORKDIR/data/gen_datasets_drop/complete_qa_data_drop.json
    fi

    echo "Running: python drop_eval.py --test_file $test_file --output_dir $outdir --model_name $model_name --model_type gemini"

    # Run the evaluation
    python drop_eval.py \
        --test_file $test_file \
        --output_dir $outdir \
        --model_name $model_name \
        --model_type gemini \
        --temperature 0.0 \
        --max_tokens 50000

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
echo "Starting multiple gemini-2.5-flash DROP evaluation runs"
echo "Total runs planned: 5"
echo "Datasets: original (human), generated (machine-generated)"
echo "Model: gemini-2.5-flash"
echo "Start time: $(date)"
echo ""

# Run 5 evaluations for each dataset type
for run in {2..5}; do
    echo "###############################################################################"
    echo "STARTING RUN $run of 5"
    echo "###############################################################################"

    # Run original data evaluation
    run_evaluation "original" $run

    # Wait a bit between runs to avoid rate limiting
    echo "Waiting 30 seconds before next dataset..."
    sleep 30

    # Run generated data evaluation
    run_evaluation "generated" $run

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
    echo "  Original data: $WORKDIR/src/eval/drop-results/chat/gemini-run$run/original"
    echo "  Generated data: $WORKDIR/src/eval/drop-results/chat/gemini-run$run/generated"
done

echo ""
echo "To run DROP mixed-effects analysis, use:"
echo "python mixed_effects_drop_consistency.py gemini 5"