from ast import parse
import os
import random
import token
import jsonlines
from tqdm import tqdm
import time
import sys
import json
from huggingface_hub import login

# Add parent directories to path for imports
sys.path.append(os.path.join(os.path.dirname(__file__), ".."))
sys.path.append(os.path.join(os.path.dirname(__file__), "..", ".."))
from models import load_model
from edit.utils import read_data_drop
from lm_harness_utils import get_metrics

import openai
from openai import OpenAI

try:
    import anthropic
    ANTHROPIC_AVAILABLE = True
except ImportError:
    ANTHROPIC_AVAILABLE = False

try:
    from google import genai
    GEMINI_AVAILABLE = True
except ImportError:
    GEMINI_AVAILABLE = False

FEW_SHOT_DATA = os.path.join(os.path.dirname(__file__), "..", "..", "..", "data", "drop_dataset", "drop_dataset_dev.json")

def read_data(filename):
    data = []

    with open(filename, "r", encoding='utf-8') as f:
        data = json.load(f)
    return data

bundle_key = (lambda instance : (instance["passage"], instance["og_question"]))
def bundler(data):
    from itertools import groupby
    all_bundles =[
                list(bundle)
                for (original_passage, og_question), bundle in
                groupby (
                            sorted(data, key=bundle_key),
                            key = bundle_key
                        )
            ]
    
    # Complete bundles for now are just compositional/generated qs
    complete_bundles =      [bundle for bundle in all_bundles if len(bundle) == 2] #only return complete bundles
    incomplete_bundles =    [bundle for bundle in all_bundles if len(bundle) != 2] #only return complete bundles
    return complete_bundles, incomplete_bundles

def _parse_instance(instance):
    passage = f"Passage: {instance['sentence1']}" # # # # # "Passage: " + instance["sentence1"] + "\nQuestion: " + instance["sentence2"]
    gold_response = instance['label']
    return passage, gold_response

def _get_system_message():
    return  {
                "role":"system",
                "content":"I will give you a series of passages for context and a question to answer with respect to that passage. Depending on the context, the answer can be a number, a date, or a span of text from the question or passage. For numerical answers, provide just the number with no units or signs, and round all decimals to the second decimal place. (i.e. 12.286 would be 12.29) For spans, provide the simplest span directly from the question or passage that answers the question. For dates, output the date in the format \"'<day>', '<month>', '<year>'\", so for example march 25, 2002 would be \"25, March, 2002\", and april 1882 would be \" , April, 1882\". Questions can have only one correct answer. Provide JUST the answer with no additional text."
                # # # # # "In this task, you’re expected to write answers to questions involving reasoning about negation. The answer to the question should be \"yes\", \"no\", a phrase in the passage, or \"don't know\", if the passage does not provide information needed to answer the question.  Questions can have only one correct answer.\n"
            }

def _format_user_message(text):
    user_message =  {
                        "role":"user",
                        "content":text
                    }
    return user_message

def _sample_fewshot_examples(data, n):
    return random.sample(data, n)

def _format_fewshot_message(instance, data):
    fewshot_examples = _sample_fewshot_examples(data, 3)
    fewshot_text = ""
    for example in fewshot_examples:
        qa_pairs = example['qa_pairs']
        qa_pair = random.choice(qa_pairs)
        answer = ""
        if qa_pair['answer']["number"] != "":
            answer = qa_pair['answer']["number"]
        elif qa_pair['answer']["spans"] != []:
            answer = qa_pair['answer']["spans"][0]
        elif qa_pair['answer']["date"]["day"] != "" or qa_pair['answer']["date"]["month"] != "" or qa_pair['answer']["date"]["year"] != "":
            answer = f"{qa_pair['answer']['date']['day']}/{qa_pair['answer']['date']['month']}/{qa_pair['answer']['date']['year']}"
        fewshot_text += f"Passage: {example['passage']}\nQuestion: {qa_pair['question']}\nAnswer: {answer}\n"
    fewshot_text += f"Passage: {instance['passage']}\nQuestion: {instance['gen_question']}\nAnswer:"

    fewshot_message =  {
        "role":"user",
        "content":fewshot_text
    }
    return fewshot_message

def _format_assistant_message(text):
    return  {
                "role":"assistant",
                "content":text
            }

def query_gpt4(messages, args):
    #print("ERROR, YOU HAVE CALLED TO THE API")
    #1 / 0
    
    response = client.chat.completions.create (
                                            model=args.model_name,
                                            messages=messages,
                                            temperature=args.temperature,
                                            max_tokens=args.max_tokens,
                                            top_p=args.top_p,
                                            frequency_penalty=args.frequency_penalty,
                                            presence_penalty=args.presence_penalty
                                            )
    #return response['choices'][0]['message']['content']
    return response.choices[0].message.content

def query_o1(messages, client, args):
    response = client.chat.completions.create (
                                            model=args.model_name,
                                            messages=messages,
                                            )
    return response.choices[0].message.content

def query_claude(messages, args):
    """Query Claude using Anthropic API"""
    if not ANTHROPIC_AVAILABLE:
        raise ImportError("anthropic package not available. Install with: pip install anthropic")

    try:
        # Get API key from environment variable
        api_key = os.environ.get('ANTHROPIC_API_KEY')
        if not api_key:
            raise ValueError("ANTHROPIC_API_KEY environment variable not set")

        client = anthropic.Anthropic(api_key=api_key)

        # Convert OpenAI format messages to Claude format
        claude_messages = []
        system_message = None

        for message in messages:
            if message["role"] == "system":
                system_message = message["content"]
            elif message["role"] in ["user", "assistant"]:
                # Only add messages with non-empty content
                content = message["content"].strip() if message["content"] else ""
                if content:
                    claude_messages.append({
                        "role": message["role"],
                        "content": content
                    })

        # Ensure we have at least one message
        if not claude_messages:
            print("Warning: No valid messages to send to Claude")
            return ""

        # Create the request
        request_params = {
            "model": args.model_name,
            "max_tokens": args.max_tokens,
            "messages": claude_messages,
            "thinking": {"type": "enabled", "budget_tokens": 5000}
        }

        # Add system message if present
        if system_message:
            request_params["system"] = system_message

        # Add temperature if > 0
        if args.temperature and args.temperature > 0:
            request_params["temperature"] = args.temperature

        response = client.messages.create(**request_params)

        # Handle different types of content blocks (thinking blocks and text blocks)
        for content in response.content:
            if hasattr(content, 'text') and content.type == 'text':
                return content.text

        # Fallback: if no text content found, return empty string
        return ""

    except Exception as e:
        print(f"Claude API Call Failed: {e}")
        return ""

def query_gemini(messages, args):
    """Query Gemini using Open AI API"""

    try:
        client = OpenAI(
            api_key=os.environ.get("GEMINI_API_KEY"),
            base_url="https://generativelanguage.googleapis.com/v1beta/openai/"
        )

        response = client.chat.completions.create(
                model=args.model_name,
                messages=messages,
                temperature=args.temperature,
                max_tokens=args.max_tokens
            )

        if response.choices and response.choices[0].message.content:
            return response.choices[0].message.content
        else:
            print(f"Warning: Empty response from Gemini API for model {args.model_name}")
            return None

    except Exception as e:
        print(f"Error querying Gemini API: {e}")
        print(f"Model: {args.model_name}")
        print(f"Messages: {messages}")
        return None

def parse_answer(answer):
    # NOTE: Everything is returned as a tuple for uniformity and hashability.
    if answer["number"] != "":
        return (str(answer["number"]),)
    if answer["spans"] != []:
        return tuple(answer["spans"])
    return (
        " ".join(
            [answer["date"]["day"], answer["date"]["month"], answer["date"]["year"]]
        ).strip(),
    )

def get_answers(labels):
    # code is taken from Eleuther lm eval harness
    answers = []
    if "number" in labels:
        for number in labels["number"]:
            answers.append({"number": number, "spans": [], "date": {}})
    if "span" in labels:
        for span in labels["span"]:
            answers.append({"number": "", "spans": span, "date": {}})
    if "date" in labels:
        for date in labels["date"]:
            answers.append({"number": "", "spans": [], "date": date})
    answers_set = set()
    for candidate in answers:
        answer = parse_answer(candidate)
        if answer in answers_set:
            continue
        answers_set.add(answer)
    return answers_set

def process_results(preds, golds):
    max_em = 0
    max_f1 = 0

    for gold_answer in golds:
        exact_match, f1_score = get_metrics(preds, gold_answer)
        if gold_answer[0].strip():
            max_em = max(max_em, exact_match)
            max_f1 = max(max_f1, f1_score)
    return {"em": max_em, "f1": max_f1}

def query_openai(messages, args):
    if args.model_name.startswith("gpt-4"):
        return query_gpt4(messages, args)
    elif args.model_name.startswith("o1") or args.model_name.startswith("o3"):
        return query_o1(messages, client, args)
    else:
        raise ValueError("OpenAI Model name not recognized/supported")

def incomplete_chat_eval(bundle, data, args, model=None):
    gold_responses = ["", ""]
    model_responses = ["", ""]

    for i, instance in enumerate(bundle):
        edit_id = instance["edit_id"]
        messages = [
            _get_system_message(),
            _format_fewshot_message(instance, data)
        ]
        if edit_id == 1:
            gold_responses[0] = parse_answer(instance['answer'])
            if args.model_type =="huggingface":
                model_responses[0] = model(messages)
            elif args.model_type == "openai":
                model_responses[0] = query_openai(messages, args)
            elif args.model_type == "claude":
                model_responses[0] = query_claude(messages, args)
            elif args.model_type == "gemini":
                model_responses[0] = query_gemini(messages, args)
            messages.append(_format_assistant_message(model_responses[0]))
        elif edit_id == 2:
            gold_responses[1] = parse_answer(instance['answer'])
            if args.model_type =="huggingface":
                model_responses[1] = model(messages)
            elif args.model_type == "openai":
                model_responses[1] = query_openai(messages, args)
            elif args.model_type == "claude":
                model_responses[1] = query_claude(messages, args)
            elif args.model_type == "gemini":
                model_responses[1] = query_gemini(messages, args)
            messages.append(_format_assistant_message(model_responses[1]))
    results = {}
    if edit_id == 1:
        results["gen_q"] = process_results(model_responses[0], gold_responses[0])
    elif edit_id == 2:
        results["compositional"] = process_results(model_responses[1], gold_responses[1])
    return {
        "model_responses": model_responses,
        "gold_responses": gold_responses,
        "messages": messages,
        "results": results
    }


def incomplete_bundle_eval(bundles, args, model=None):
    results = dict()
    data = read_data_drop(FEW_SHOT_DATA)
    data = data[100:]
    for bundle in tqdm(bundles):
        key = bundle_key(bundle[0])
        result = incomplete_chat_eval(bundle,data, args, model)
        results[key] = result

    overall_sum = 0
    overall_count = 0
    category_sums = {
        "gen_q": 0,
        "compositional": 0
    }
    category_counts = {
        "gen_q": 0,
        "compositional": 0
    }
    for result in results.values():
        for category, scores in result['results'].items():
            if category == "gen_q":
                category_sums["gen_q"] += scores["f1"]
                category_counts["gen_q"] += 1
                overall_sum += scores["f1"]
                overall_count += 1
            elif category == "compositional":
                category_sums["compositional"] += scores["f1"]
                category_counts["compositional"] += 1
                overall_sum += scores["f1"]
                overall_count += 1
    
    overall_f1 = overall_sum / overall_count if overall_count > 0 else 0
    gen_q_f1 = category_sums["gen_q"] / category_counts["gen_q"] if category_counts["gen_q"] > 0 else 0
    compositional_f1 = category_sums["compositional"] / category_counts["compositional"] if category_counts["compositional"] > 0 else 0

    return {
        "overall_f1": overall_f1,
        "gen_q_f1": gen_q_f1,
        "compositional_f1": compositional_f1,
        "category_sums": category_sums,
        "category_counts": category_counts,
        "results": results
    }

def bundle_chat_eval(bundle, data, args, model=None):
    gen_q_instance = [instance for instance in bundle if instance["edit_id"] == 1][0]
    compositional_instance = [instance for instance in bundle if instance["edit_id"] == 2][0]
    results = {}

    gold_responses = ["", ""]
    model_responses = ["", ""]

    gold_responses[0] = parse_answer(gen_q_instance['answer'])
    gold_responses[1] = parse_answer(compositional_instance['answer'])

    #user_message_text, gold_responses[1] = _parse_instance(gen_q_instance)
    gen_q_messages = [
        _get_system_message(),
        _format_fewshot_message(gen_q_instance, data)
    ]

    if args.model_type == "huggingface":
        model_responses[0] = model(gen_q_messages)
    elif args.model_type == "openai":
        model_responses[0] = query_openai(gen_q_messages, args)
    elif args.model_type == "claude":
        model_responses[0] = query_claude(gen_q_messages, args)
    elif args.model_type == "gemini":
        model_responses[0] = query_gemini(gen_q_messages, args)
    gen_q_messages.append(_format_assistant_message(model_responses[0]))

    #user_message_text, gold_responses[2] = _parse_instance(compositional_instance)

    compositional_messages = [
        _get_system_message(),
        _format_fewshot_message(compositional_instance, data)
    ]
    if args.model_type == "huggingface":
        model_responses[1] = model(compositional_messages)
    elif args.model_type == "openai":
        model_responses[1] = query_openai(compositional_messages, args)
    elif args.model_type == "claude":
        model_responses[1] = query_claude(compositional_messages, args)
    elif args.model_type == "gemini":
        model_responses[1] = query_gemini(compositional_messages, args)
    compositional_messages.append(_format_assistant_message(model_responses[1]))

    results = {}
    results["gen_q"] = process_results(model_responses[0], gold_responses[0])
    results["compositional"] = process_results(model_responses[1], gold_responses[1])

    results["consistency"] = [0, 0]
    if results["gen_q"]["f1"] > 0.8 and results["compositional"]["f1"] > 0.8:
        results["consistency"][0] = 1
        results["consistency"][1] = 1
    elif results["gen_q"]["f1"] > 0.8:
        results["consistency"][0] = 1
    elif results["compositional"]["f1"] > 0.8:
        results["consistency"][1] = 1
    results["bundle_consistency"] = 1 if results["gen_q"]["f1"] > 0.8 and results["compositional"]["f1"] > 0.8 else 0

    return  {
                "model_responses" : model_responses,
                "gold_responses" : gold_responses,
                "gen_q_messages" : gen_q_messages,
                "compositional_messages" : compositional_messages,
                "results" : results
            }

def chat_eval(bundles, args, model=None):
    results = dict()

    data = read_data_drop(FEW_SHOT_DATA)
    data = data[100:]

    for bundle in tqdm(bundles):
        key = bundle_key(bundle[0])
        result = bundle_chat_eval(bundle, data, args, model)
        results[key] = result

    category_sums = {
        "gen_q": sum(result["results"]["gen_q"]["f1"] for result in results.values()),
        "compositional": sum(result["results"]["compositional"]["f1"] for result in results.values())    }
    category_counts = {
        "gen_q": len([result for result in results.values()]),
        "compositional": len([result for result in results.values()])
    }

    gen_q_f1 = sum(result["results"]["gen_q"]["f1"] for result in results.values()) / len(results)
    compositional_f1 = sum(result["results"]["compositional"]["f1"] for result in results.values()) / len(results)
    avg_f1 = (gen_q_f1 + compositional_f1) / 2

    gen_q_consistency = sum(result["results"]["consistency"][0] for result in results.values())/len(results)
    compositional_consistency = sum(result["results"]["consistency"][1] for result in results.values())/len(results)

    gen_q_em = sum(result["results"]["gen_q"]["em"] for result in results.values()) / len(results)
    compositional_em = sum(result["results"]["compositional"]["em"] for result in results.values()) / len(results)
    avg_em = (gen_q_em + compositional_em) / 2

    bundle_consistency = sum(result["results"]["bundle_consistency"] for result in results.values()) / len(results)

    return  {
                "f1": avg_f1,

                "gen_q_f1": gen_q_f1,
                "compositional_f1": compositional_f1,

                "gen_q_consistency": gen_q_consistency,
                "compositional_consistency": compositional_consistency,

                "bundle_consistency": bundle_consistency,
                "em": avg_em,
                "gen_q_em": gen_q_em,
                "compositional_em": compositional_em,

                "category_sums": category_sums,
                "category_counts": category_counts,

                "results":results
            }
    
def run_gpt4_drop(test_data, output_dir, args):
    model = None
    if args.model_type == "huggingface":
        model_name_mapping = {
            "meta-llama/Llama-3.3-70B-Instruct": "llama3_3_70b",
            "mistralai/Mistral-Large-Instruct-2407": "mistral_large",
            "Qwen/Qwen2.5-72B-Instruct": "qwen2_5_72B"
        }
        internal_model_name = model_name_mapping.get(args.model_name, args.model_name)
        model = load_model(internal_model_name, args)

    bundles, incomplete_bundles = bundler(test_data)
    
    eval_result = chat_eval(bundles, args, model)

    incomplete_bundle_eval_results = incomplete_bundle_eval(incomplete_bundles, args, model)

    combined_gen_q_f1 = (eval_result["category_sums"]["gen_q"] + incomplete_bundle_eval_results["category_sums"]["gen_q"]) / (eval_result["category_counts"]["gen_q"] + incomplete_bundle_eval_results["category_counts"]["gen_q"])
    combined_compositional_f1 = (eval_result["category_sums"]["compositional"] + incomplete_bundle_eval_results["category_sums"]["compositional"]) / (eval_result["category_counts"]["compositional"] + incomplete_bundle_eval_results["category_counts"]["compositional"])
    combined_results = {
        "f1": (sum(eval_result["category_sums"].values()) + sum(incomplete_bundle_eval_results["category_sums"].values())) / (sum(eval_result["category_counts"].values()) + sum(incomplete_bundle_eval_results["category_counts"].values())),
        "gen_q_f1": combined_gen_q_f1,
        "compositional_f1": combined_compositional_f1
    }

    #store the individual results
    individual_results = eval_result.pop("results")
    with jsonlines.open(os.path.join(output_dir, "completed_bundle_results.json"), "w") as writer:
        for i, bundle in enumerate(bundles):
            instance_key = bundle_key(bundle[0])
            model_responses = individual_results[instance_key]['model_responses']
            gold_responses = individual_results[instance_key]['gold_responses']
            gen_q_messages = individual_results[instance_key]['gen_q_messages']
            scores = individual_results[instance_key]['results']
            compositional_messages = individual_results[instance_key]['compositional_messages']
            

            writer.write(f"Results for bundle: {i}/{len(bundles)} \n\n")
            writer.write(f"Model responses: {model_responses}\n\n")
            writer.write(f"Gold responses: {gold_responses}\n\n")
            writer.write(f"Scoring results: {scores}\n\n")


            writer.write(f"Gen Q messages: \n-----------------------------------\n")
            for message in gen_q_messages:
                writer.write(f"{message['role']}: {message['content']}\n")
            writer.write(f"Compositional messages: \n-----------------------------------\n")
            for message in compositional_messages:
                writer.write(f"{message['role']}: {message['content']}\n")
    
    individual_results = incomplete_bundle_eval_results.pop("results")
    with open(os.path.join(output_dir, "incomplete_bundle_results.json"), "w") as writer:
        for i, bundle in enumerate(incomplete_bundles):
            instance_key = bundle_key(bundle[0])
            model_responses = individual_results[instance_key]['model_responses']
            gold_responses = individual_results[instance_key]['gold_responses']
            messages = individual_results[instance_key]['messages']
            scores = individual_results[instance_key]['results']

            writer.write(f"Results for bundle: {i}/{len(incomplete_bundles)} \n\n")
            writer.write(f"Model responses: {model_responses}\n\n")
            writer.write(f"Gold responses: {gold_responses}\n\n")
            writer.write(f"Scoring results: {scores}\n\n")

    print(f"Results for file: {args.test_file}")
    print(eval_result)
    with jsonlines.open(os.path.join(output_dir, "aggregate.json"), "w") as writer:
        writer.write(f"Complete Bundle Results: {eval_result}")
        writer.write(f"Incomplete Bundle Results: {incomplete_bundle_eval_results}")
        writer.write(f"Combined Bundle Results: {combined_results}")
    

def main(args):
    global client
    test_data = read_data(args.test_file)

    if args.hk is not None:
        login(token = args.hk)

    if not os.path.exists(args.output_dir):
        os.mkdir(args.output_dir)
        
    openai.api_key = os.environ.get("OPENAI_API_KEY")
    client = OpenAI()
    print("Output directory: ", args.output_dir)

    run_gpt4_drop(test_data, args.output_dir, args)


def get_args():
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument("--test_file", type=str, default="")
    parser.add_argument("--model_name", type=str, default="gpt-4-turbo-2024-04-09")
    parser.add_argument("--output_dir", type=str, default="./")
    parser.add_argument("--model_type", type=str, default="huggingface", choices=["huggingface", "openai", "claude", "gemini"])
    parser.add_argument("--hk", type=str, default=None)
    parser.add_argument("--max_seq_len", type=int, default=128000, help="128000 gpt4")
    parser.add_argument("--temperature", type=float, default=0.0)
    parser.add_argument("--max_tokens", type=int, default=16)
    parser.add_argument("--top_p", type=float, default=1.0)
    parser.add_argument("--frequency_penalty", type=float, default=0.0)
    parser.add_argument("--presence_penalty", type=float, default=0.0)

    args = parser.parse_args()
    return args

if __name__ == "__main__":
    args = get_args()
    main(args)