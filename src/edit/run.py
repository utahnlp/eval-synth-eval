#!/usr/bin/env python3
"""
Main script for running experiments with the CondaQA framework.

This script allows you to run various workflows on data using different models.
It supports both local models (transformers-based) and API-based models.

Example usage:
    python run.py -m gpt2024 -w create_scope_edit -d data/condaqa_dev.json -s 0 -n 10
"""

import os
import sys

# Allow local imports from the current directory
sys.path.append(os.getcwd())

# Set up transformers cache if not already configured
if "TRANSFORMERS_CACHE" not in os.environ:
    os.environ["TRANSFORMERS_CACHE"] = os.path.expanduser("~/.cache/huggingface")

import argparse
from utils import *
from models import *
from workflows import *

def generate_report(instances, golds, outputs, conversations):
    """
    Generate a report from the experimental results.

    This is a placeholder function that can be customized based on your needs.
    You might want to compute metrics, save results, or generate visualizations.
    """
    # Example: compute accuracy for classification tasks
    # def mean(A):
    #     return sum(A)/len(A) if len(A) > 0 else 0
    # scores = {1:[], 2:[], 3:[]}
    # for instance, gold, output in zip(instances, golds, outputs):
    #     scores[instance['PassageEditID']].append(gold == output)
    # for key, value in scores.items():
    #     print(key, mean(value))
    pass

def main(args, api_key):
    """
    Main function that runs the experiment.

    Args:
        args: Parsed command-line arguments
        api_key: API key for models that require it (optional)
    """
    print(f"Running experiment with args: {args}")

    # Pass API key to model if provided
    model_args = []
    if api_key is not None:
        model_args.append(api_key)
    elif args.model_args:
        model_args.append(args.model_args)

    # Run the experiment
    run(
        data=read_data(
            args.data,
            # Filter to include only original passages (PassageEditID == 0)
            # Change this line to include different types of data as needed
            include=(lambda instance: instance['PassageEditID'] == 0)
        )[slice(args.s, args.s + args.n)],
        pipeline=Pipeline(
            load_model(args.model, *model_args),
            load_workflow(args.workflow)
        ),
        per_instance_callback=lambda instance, gold, output, conversation: print(
            f'{str(conversation)}\n\nINPUT:\n{str(instance["original passage"])}\nOUTPUT:\n{str(output)}\n'
        ),
        report_generator=generate_report
    )

if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="Run experiments with the CondaQA framework",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter
    )

    parser.add_argument(
        "-m", "--model",
        type=str,
        required=True,
        help="Model to use (e.g., 'gpt2024', 'llama2', 'mistral', 'dummy')"
    )

    parser.add_argument(
        "-a", "--model_args",
        type=str,
        help="Additional arguments to pass to the model"
    )

    parser.add_argument(
        "-w", "--workflow",
        type=str,
        required=True,
        help="Workflow to run (see workflows.py for available options)"
    )

    parser.add_argument(
        "-d", "--data",
        type=str,
        required=True,
        help="Path to the data file (usually a .json or .jsonl file)"
    )

    parser.add_argument(
        "-s", "--s",
        type=int,
        default=0,
        help="Number of instances to skip (for resuming experiments)"
    )

    parser.add_argument(
        "-n", "--n",
        type=int,
        required=True,
        help="Number of instances to process"
    )

    parser.add_argument(
        "-k", "--key",
        type=str,
        help="API key for models that require it (alternatively set OPENAI_API_KEY environment variable)"
    )

    args = parser.parse_args()

    # Extract API key and remove from args to avoid printing it
    api_key = args.key
    if api_key is not None:
        delattr(args, 'key')

    main(args, api_key)