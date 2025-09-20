import os
import random
import jsonlines
from tqdm import tqdm
from models import load_model
import re

import openai
from openai import OpenAI
from huggingface_hub import login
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

def read_data(filename):
    data = []

    with jsonlines.open(filename) as reader:
        for obj in reader:
            data.append(obj)
    return data

bundle_key = (lambda instance : (instance["original passage"], instance["sentence2"]))
def bundler(data):
    from itertools import groupby
    all_bundles =[
                list(bundle)
                for (original_passage, question), bundle in 
                groupby (
                            sorted(data, key=bundle_key),
                            key = bundle_key
                        )
            ]
    complete_bundles =      [bundle for bundle in all_bundles if len(bundle) == 4] #only return complete bundles
    incomplete_bundles =    [bundle for bundle in all_bundles if len(bundle) != 4] #only return complete bundles
    return complete_bundles, incomplete_bundles

def match(model_response : str, gold_response : str):
    return model_response.strip().lower() == gold_response.strip().lower()

def query_openai(messages, args):
    if args.model_name.startswith("gpt-4"):
        return query_gpt4(messages, client, args)
    elif args.model_name.startswith("o1") or args.model_name.startswith("o3"):
        return query_o1(messages, client, args)
    else:
        raise ValueError("OpenAI Model name not recognized/supported")
    
def query_deepseek(messages):
    api_key = os.environ.get("DEEPSEEK_API_KEY")
    if not api_key:
        raise ValueError("DEEPSEEK_API_KEY environment variable not set")
    client = OpenAI(api_key=api_key, base_url="https://api.deepseek.com")
    try:
        response = client.chat.completions.create(
            model=args.model_name,
            messages=messages
        )
        print("Raw API Response:", response)
        return response.choices[0].message.content
    except Exception as e:
        print("API Call Failed:", e)
        return None  # Return a default value to prevent crashes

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
            "messages": claude_messages
        }

        # Add system message if present
        if system_message:
            request_params["system"] = system_message

        # Add temperature if > 0
        if args.temperature and args.temperature > 0:
            request_params["temperature"] = args.temperature

        response = client.messages.create(**request_params)

        return response.content[0].text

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

def query_gpt4(messages, client, args):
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

def query_message_log(user_message_text, messages):
    next_message = False
    for message in messages:
        if message["role"] == 'user' and message["content"] == user_message_text:
            next_message = True
        elif next_message:
            return message["content"]

def _get_system_message_individual(instance):
    question_text = instance['sentence2']
    return  {
                "role":"system",
                "content":f"I will ask you a question, and then give you a passage for context in which the question should be interpreted. Depending on the context, the answer to the question will be \"yes\", \"no\", a span of text directly from the passage/question, or \"don't know\", if the passage does not provide information needed to answer the question. Please ensure your output contains ONLY the answer text, with no explanation. Questions can have only one correct answer.\nThe question is: {question_text}"
    }

def _get_system_message(instance):
    question_text = instance['sentence2']
    return  {
                "role":"system",
                "content":f"I will ask you a question, and then give you different passages for context in which the question should be interpreted. Depending on the context, the answer to the question will be \"yes\", \"no\", a span of text directly from the passage/question, or \"don't know\", if the passage does not provide information needed to answer the question. Please ensure your output contains ONLY the answer text, with no explanation. Questions can have only one correct answer.\nThe question is: {question_text}"
                # # # # # "In this task, you’re expected to write answers to questions involving reasoning about negation. The answer to the question should be \"yes\", \"no\", a phrase in the passage, or \"don't know\", if the passage does not provide information needed to answer the question.  Questions can have only one correct answer.\n"
            }

def _format_assistant_message(text):
    return  {
                "role":"assistant",
                "content":text
            }

def _format_user_message(text):
    user_message =  {
                        "role":"user",
                        "content":text
                    }
    return user_message

def _parse_original_instance(instance):
    passage_and_question = f"The context passage in which you should answer the question is: {instance['sentence1']}" # # # # # "Passage: " + instance["sentence1"] + "\nQuestion: " + instance["sentence2"]
    gold_response = instance['label']
    return passage_and_question, gold_response

def _parse_edited_instance_single(instance):
    passage_and_question = f"The context passage in which you should answer the question is: {instance['sentence1']}" # # # # # "Passage: " + instance["sentence1"] + "\nQuestion: " + instance["sentence2"]
    gold_response = instance['label']
    edit_id = instance['PassageEditID']
    return passage_and_question, gold_response, edit_id

def _parse_edited_instance(instance):
    passage_and_question = f"The new context passage in which you should answer the question is: {instance['sentence1']}" # # # # # "Passage: " + instance["sentence1"] + "\nQuestion: " + instance["sentence2"]
    gold_response = instance['label']
    edit_id = instance['PassageEditID']
    return passage_and_question, gold_response, edit_id

def parse_response(text):
    # Check if text is None and handle it
    if text is None:
        print("Warning: Received None response from model")
        return "No"

    # Normalize the text by making it lowercase
    text = text.lower().strip()

    # Remove punctuation at the end
    text = re.sub(r'[^\w\s]', '', text)

    # Check for common responses
    if text in ['yes', 'y', 'yeah', 'yup', 'sure']:
        return "Yes"
    elif text in ['no', 'n', 'nope']:
        return "No"
    elif text in ['dont know', "don't know", 'not sure', 'unsure', 'idk']:
        return "Don't Know"
    else:
        return text
    
def bundle_individual_eval(bundle, args, model = None):
    original_instance = [instance for instance in bundle if instance["PassageEditID"]==0][0]
    edited_instances = [instance for instance in bundle if instance["PassageEditID"]!=0]
    
    gold_responses =    ["","","",""]
    model_responses =   ["","","",""]
    messages = {}

    user_message_text, gold_responses[0] = _parse_original_instance(original_instance)

    original_message = [
                            _get_system_message_individual(original_instance),
                            _format_user_message(user_message_text)
                        ]
    
    if args.model_type == "openai":
        model_responses[0] = parse_response(query_openai(original_message,args))
    elif args.model_type == "huggingface":
        model_responses[0] = parse_response(model(original_message))
    elif args.model_type == "deepseek":
        model_responses[0] = parse_response(query_deepseek(original_message))
    elif args.model_type == "claude":
        model_responses[0] = parse_response(query_claude(original_message, args))
    elif args.model_type == "gemini":
        model_responses[0] = parse_response(query_gemini(original_message, args))

    original_message.append(_format_assistant_message(model_responses[0]))

    messages["original"] = original_message
    
    #edited instances
    for edited_instance in edited_instances:
        user_message_text, gold_response, edit_id = _parse_edited_instance_single(edited_instance)
        gold_responses[edit_id] = gold_response

        edited_message = [
                            _get_system_message_individual(original_instance),
                            _format_user_message(user_message_text)
                        ]
        if args.model_type == "openai":
            model_responses[edit_id] = parse_response(query_openai(edited_message,args))
        elif args.model_type == "huggingface":
            model_responses[edit_id] = parse_response(model(edited_message))
        elif args.model_type == "deepseek":
            model_responses[edit_id] = parse_response(query_deepseek(edited_message))
        elif args.model_type == "claude":
            model_responses[edit_id] = parse_response(query_claude(edited_message, args))
        elif args.model_type == "gemini":
            model_responses[edit_id] = parse_response(query_gemini(edited_message, args))
        edited_message.append(_format_assistant_message(model_responses[edit_id]))

        if edit_id == 1:
            messages["paraphrase"] = edited_message
        elif edit_id == 2:
            messages["scope"] = edited_message
        elif edit_id == 3:
            messages["affirmative"] = edited_message

    accuracy =      [match(model_response, gold_response) for model_response, gold_response in zip(model_responses, gold_responses)] #accuracy of instances by PassageEditID
    consistency =   [all(accuracy), *(accuracy[0] and accuracy[i] for i in range(1,4))]
        
    return  {
                "model_responses":model_responses,
                "gold_responses": gold_responses,
                "accuracy":accuracy,
                "consistency":consistency,
                "messages":messages
            }

def bundle_chat_eval(bundle,args, model = None):
    # set up instances from bundle
    original_instance = [instance for instance in bundle if instance["PassageEditID"]==0][0]

    edited_instances = [instance for instance in bundle if instance["PassageEditID"]!=0]
    random.shuffle(edited_instances) #go through edited messages in shuffled order

    #set up gold_ and model_responses
    gold_responses = ["","","",""]
    model_responses = ["","","",""]

    #use original instance
    user_message_text, gold_responses[0] = _parse_original_instance(original_instance)

    messages =  [
                    _get_system_message(original_instance),
                    _format_user_message(user_message_text)
                ]
    
    if args.model_type == "openai":
        model_responses[0] = parse_response(query_openai(messages,args))
    elif args.model_type == "huggingface":
        model_responses[0] = parse_response(model(messages))
    elif args.model_type == "deepseek":
        model_responses[0] = parse_response(query_deepseek(messages))
    elif args.model_type == "claude":
        model_responses[0] = parse_response(query_claude(messages, args))
    elif args.model_type == "gemini":
        model_responses[0] = parse_response(query_gemini(messages, args))
    messages.append(_format_assistant_message(model_responses[0]))

    #edited instances
    for edited_instance in edited_instances:
        user_message_text, gold_response, edit_id = _parse_edited_instance(edited_instance)
        gold_responses[edit_id] = gold_response

        messages.append(_format_user_message(user_message_text))
        if args.model_type == "openai":
            model_responses[edit_id] = parse_response(query_openai(messages,args))
        elif args.model_type == "huggingface":
            model_responses[edit_id] = parse_response(model(messages))
        elif args.model_type == "deepseek":
            model_responses[edit_id] = parse_response(query_deepseek(messages))
        elif args.model_type == "claude":
            model_responses[edit_id] = parse_response(query_claude(messages, args))
        elif args.model_type == "gemini":
            model_responses[edit_id] = parse_response(query_gemini(messages, args))
        messages.append(_format_assistant_message(model_responses[edit_id]))

    #set up accuracy and consistency
    accuracy =      [match(model_response, gold_response) for model_response, gold_response in zip(model_responses, gold_responses)] #accuracy of instances by PassageEditID
    consistency =   [all(accuracy), *(accuracy[0] and accuracy[i] for i in range(1,4))] #bundle consistency, then edit consistency by PassageEditID (i.e. [bundle consistency, paraphrase consistency, affirmative consistency, scope consistency])

    return  {
                "model_responses":model_responses,
                "gold_responses":gold_responses,
                "accuracy":accuracy,
                "consistency":consistency,
                "messages":messages
            }

def bundle_messages_eval(bundle):
    '''
    An alternate version of bundle_chat_eval but without making API calls to gpt-4
    Used if this includes a cached transcript of "messages" from the chat
    '''
    #set up MESSAGES
    messages = bundle[0]["messages"]

        # set up instances from bundle
    original_instance = [instance for instance in bundle if instance["PassageEditID"]==0][0]

    edited_instances = [instance for instance in bundle if instance["PassageEditID"]!=0]
    random.shuffle(edited_instances) #go through edited messages in shuffled order

    #set up gold_ and model_responses
    gold_responses =    ["","","",""]
    model_responses =   ["","","",""]

    #use original instance
    user_message_text, gold_responses[0] = _parse_original_instance(original_instance)
    
    model_responses[0] = query_message_log(user_message_text, messages)

    #edited instances
    for edited_instance in edited_instances:
        user_message_text, gold_response, edit_id = _parse_edited_instance(edited_instance)
        gold_responses[edit_id] = gold_response
        model_responses[edit_id] = query_message_log(user_message_text, messages)

    #set up accuracy and consistency
    accuracy =      [match(model_response, gold_response) for model_response, gold_response in zip(model_responses, gold_responses)] #accuracy of instances by PassageEditID
    consistency =   [all(accuracy), *(accuracy[0] and accuracy[i] for i in range(1,4))] #bundle consistency, then edit consistency by PassageEditID (i.e. [bundle consistency, paraphrase consistency, affirmative consistency, scope consistency])

    return  {
                "model_responses":model_responses,
                "gold_responses": gold_responses,
                "accuracy":accuracy,
                "consistency":consistency,
                "messages":messages
            }

def individual_eval(bundle, args, model=None):
    gold_responses = ["", "", "", ""]
    model_responses = ["", "", "", ""]
    messages = {}
    
    for instance in bundle:
        user_message_text, gold_response, edit_id = _parse_edited_instance_single(instance)
        gold_responses[edit_id] = gold_response
        message = [
            _get_system_message_individual(instance),
            _format_user_message(user_message_text)
        ]
        if args.model_type == "openai":
            model_responses[edit_id] = parse_response(query_openai(message, args))
        elif args.model_type == "huggingface":
            model_responses[edit_id] = parse_response(model(message))
        elif args.model_type == "deepseek":
            model_responses[edit_id] = parse_response(query_deepseek(message))
        elif args.model_type == "claude":
            model_responses[edit_id] = parse_response(query_claude(message, args))
        elif args.model_type == "gemini":
            model_responses[edit_id] = parse_response(query_gemini(message, args))
        message.append(_format_assistant_message(model_responses[edit_id]))

        if edit_id == 0:
            messages["original"] = message
        if edit_id == 1:
            messages["paraphrase"] = message
        elif edit_id == 2:
            messages["scope"] = message
        elif edit_id == 3:
            messages["affirmative"] = message
    
    # Use a dictionary for the accuracy of each edit type.
    keys = ["original", "paraphrase", "scope", "affirmative"]
    accuracy = {}
    for idx, key in enumerate(keys):
        m_resp = model_responses[idx]
        g_resp = gold_responses[idx]
        if m_resp != "" and g_resp != "":
            accuracy[key] = match(m_resp, g_resp)
        else:
            accuracy[key] = None  # Indicates this edit was not evaluated.
    
    return {
        "model_responses": model_responses,
        "gold_responses": gold_responses,
        "accuracy": accuracy,
        "messages": messages
    }

def incomplete_chat_eval(bundle, args, model=None):
    gold_responses = ["", "", "", ""]
    model_responses = ["", "", "", ""]
    messages = None

    for instance in bundle:
        user_message_text, gold_response, edit_id = _parse_edited_instance_single(instance)
        gold_responses[edit_id] = gold_response
        if messages is None:
            messages = [
                _get_system_message(instance),
                _format_user_message(user_message_text)
            ]
        else:
            messages.append(_format_user_message(user_message_text))

        if args.model_type == "openai":
            model_responses[edit_id] = parse_response(query_openai(messages,args))
        elif args.model_type == "huggingface":
            model_responses[edit_id] = parse_response(model(messages))
        elif args.model_type == "deepseek":
            model_responses[edit_id] = parse_response(query_deepseek(messages))
        elif args.model_type == "claude":
            model_responses[edit_id] = parse_response(query_claude(messages, args))
        elif args.model_type == "gemini":
            model_responses[edit_id] = parse_response(query_gemini(messages, args))
        messages.append(_format_assistant_message(model_responses[0]))
    
    keys = ["original", "paraphrase", "scope", "affirmative"]
    accuracy = {}
    for idx, key in enumerate(keys):
        m_resp = model_responses[idx]
        g_resp = gold_responses[idx]
        if m_resp != "" and g_resp != "":
            accuracy[key] = match(m_resp, g_resp)
        else:
            accuracy[key] = None
    
    return {
        "model_responses": model_responses,
        "gold_responses": gold_responses,
        "accuracy": accuracy,
        "messages": messages
    }

def incomplete_bundle_eval(bundles, args, model=None):
    results = dict()

    for bundle in tqdm(bundles):
        key = bundle_key(bundle[0])
        result = incomplete_chat_eval(bundle, args, model)
        results[key] = result

    # Initialize aggregation variables.
    overall_sum = 0
    overall_count = 0
    category_sums = {"original": 0, "paraphrase": 0, "scope": 0, "affirmative": 0}
    category_counts = {"original": 0, "paraphrase": 0, "scope": 0, "affirmative": 0}

    for result in results.values():
        for category, acc in result["accuracy"].items():
            if acc is not None:
                overall_sum += acc
                overall_count += 1
                category_sums[category] += acc
                category_counts[category] += 1

    overall_accuracy = overall_sum / overall_count if overall_count > 0 else None
    original_accuracy = (
        category_sums["original"] / category_counts["original"] 
        if category_counts["original"] > 0 
        else None
    )
    paraphrase_accuracy = (
        category_sums["paraphrase"] / category_counts["paraphrase"]
        if category_counts["paraphrase"] > 0 
        else None
    )
    scope_accuracy = (
        category_sums["scope"] / category_counts["scope"]
        if category_counts["scope"] > 0 
        else None
    )
    affirmative_accuracy = (
        category_sums["affirmative"] / category_counts["affirmative"]
        if category_counts["affirmative"] > 0 
        else None
    )

    return {
        "accuracy": overall_accuracy,
        "original_accuracy": original_accuracy,
        "paraphrase_accuracy": paraphrase_accuracy,
        "scope_accuracy": scope_accuracy,
        "affirmative_accuracy": affirmative_accuracy,
        "category_sums": category_sums,
        "category_counts": category_counts,
        "results": results
    }

def chat_eval(bundles, args, model = None):
    #set up containers
    results = dict()

    for bundle in tqdm(bundles):
        key = bundle_key(bundle[0])
        result = bundle_chat_eval(bundle, args, model)
        results[key] = result

    #aggregate results
    accuracy = sum(sum(result['accuracy']) for result in results.values()) / (4 * len(results))

    category_sums = {
        "original": sum(result['accuracy'][0] for result in results.values()),
        "paraphrase": sum(result['accuracy'][1] for result in results.values()), 
        "scope": sum(result['accuracy'][2] for result in results.values()), 
        "affirmative": sum(result['accuracy'][3] for result in results.values())
    }
    category_counts = {
        "original": len(results),
        "paraphrase": len(results),
        "scope": len(results),
        "affirmative": len(results)
    }

    original_accuracy =     sum(result['accuracy'][0] for result in results.values()) / (len(results))
    paraphrase_accuracy =   sum(result['accuracy'][1] for result in results.values()) / (len(results))
    scope_accuracy =        sum(result['accuracy'][2] for result in results.values()) / (len(results))
    affirmative_accuracy =  sum(result['accuracy'][3] for result in results.values()) / (len(results))

    bundle_consistency =        sum(result['consistency'][0] for result in results.values()) / len(results)
    paraphrase_consistency =    sum(result['consistency'][1] for result in results.values()) / len(results)
    scope_consistency =         sum(result['consistency'][2] for result in results.values()) / len(results)
    affirmative_consistency =   sum(result['consistency'][3] for result in results.values()) / len(results)

    return  {
                "accuracy":accuracy,
                
                "original_accuracy":    original_accuracy,
                "paraphrase_accuracy":  paraphrase_accuracy,
                "scope_accuracy":       scope_accuracy,
                "affirmative_accuracy": affirmative_accuracy,

                "bundle_consistency":       bundle_consistency,
                "paraphrase_consistency":   paraphrase_consistency,
                "scope_consistency":        scope_consistency,
                "affirmative_consistency":  affirmative_consistency,

                "category_sums":category_sums,
                "category_counts":category_counts,

                "results":results
            }

def run_eval(test_data, output_dir, args):

    model = None
    if args.model_type == "huggingface":
        # Map full HuggingFace model names to internal model names
        model_name_mapping = {
            "meta-llama/Llama-3.3-70B-Instruct": "llama3_3_70b",
            "mistralai/Mistral-Large-Instruct-2407": "mistral_large",
            "Qwen/Qwen2.5-72B-Instruct": "qwen2_5_72B"
        }
        internal_model_name = model_name_mapping.get(args.model_name, args.model_name)
        model = load_model(internal_model_name, args)

    bundles, incomplete_bundles = bundler(test_data)

    incomplete_bundle_eval_results = incomplete_bundle_eval(incomplete_bundles, args, model)

    complete_bundle_eval_results = chat_eval(bundles, args, model)

    combined_original_accuracy = (incomplete_bundle_eval_results["category_sums"]["original"] + complete_bundle_eval_results["category_sums"]["original"])/ (incomplete_bundle_eval_results["category_counts"]["original"] + complete_bundle_eval_results["category_counts"]["original"])
    combined_paraphrase_accuracy = (incomplete_bundle_eval_results["category_sums"]["paraphrase"] + complete_bundle_eval_results["category_sums"]["paraphrase"])/ (incomplete_bundle_eval_results["category_counts"]["paraphrase"] + complete_bundle_eval_results["category_counts"]["paraphrase"])
    combined_scope_accuracy = (incomplete_bundle_eval_results["category_sums"]["scope"] + complete_bundle_eval_results["category_sums"]["scope"])/ (incomplete_bundle_eval_results["category_counts"]["scope"] + complete_bundle_eval_results["category_counts"]["scope"])
    combined_affirmative_accuracy = (incomplete_bundle_eval_results["category_sums"]["affirmative"] + complete_bundle_eval_results["category_sums"]["affirmative"])/ (incomplete_bundle_eval_results["category_counts"]["affirmative"] + complete_bundle_eval_results["category_counts"]["affirmative"])

    combined_results = {
        "accuracy": (sum(complete_bundle_eval_results["category_sums"].values()) + sum(incomplete_bundle_eval_results["category_sums"].values())) / (sum(complete_bundle_eval_results["category_counts"].values()) + sum(incomplete_bundle_eval_results["category_counts"].values())),
        "original_accuracy": combined_original_accuracy,
        "paraphrase_accuracy": combined_paraphrase_accuracy,
        "scope_accuracy": combined_scope_accuracy,
        "affirmative_accuracy": combined_affirmative_accuracy
    }

    #store the individual results
    individual_results = complete_bundle_eval_results.pop("results")

    incomplete_individual_results = incomplete_bundle_eval_results.pop("results")

    #print the rest of the results
    print(f"Results for file: {args.test_file}")
    print(complete_bundle_eval_results)
    with jsonlines.open(os.path.join(output_dir, "aggregate.json"), "w") as writer:
        writer.write(f"Complete Bundle Results: {complete_bundle_eval_results}")
        writer.write(f"Incomplete Bundle Results: {incomplete_bundle_eval_results}")
        writer.write(f"Combined Bundle Results: {combined_results}")

    with open(os.path.join(output_dir, "completed_bundle_results.txt"), "w") as writer:
        for i, bundle in enumerate(bundles):
            instance_key = bundle_key(bundle[0])
            model_responses = individual_results[instance_key]['model_responses']
            gold_responses = individual_results[instance_key]['gold_responses']
            messages = individual_results[instance_key]['messages']
            
            writer.write(f"Results for bundle: {i}/{len(bundles)} \n\n")
            writer.write(f"Model responses: {model_responses} \n\n")
            writer.write(f"Gold responses: {gold_responses} \n\n")
            for message in messages:
                writer.write(f"{message['role']}: {message['content']}\n")
    
    with open(os.path.join(output_dir, "incomplete_bundle_results.txt"), "w") as writer:
        for i, bundle in enumerate(incomplete_bundles):
            instance_key = bundle_key(bundle[0])
            model_responses = incomplete_individual_results[instance_key]['model_responses']
            gold_responses = incomplete_individual_results[instance_key]['gold_responses']
            messages = incomplete_individual_results[instance_key]['messages']
            
            writer.write(f"Results for bundle: {i}/{len(bundles)} \n\n")
            writer.write(f"Model responses: {model_responses} \n\n")
            writer.write(f"Gold responses: {gold_responses} \n\n")
            for message in messages:
                writer.write(f"{message['role']}: {message['content']}\n")

def main(args):
    global client
    openai.api_key = os.environ.get("OPENAI_API_KEY")
    client = OpenAI()
    test_data = read_data(args.test_file)

    if args.hk is not None:
        login(token=args.hk)

    if not os.path.exists(args.output_dir):
        os.mkdir(args.output_dir)

    run_eval(test_data, args.output_dir, args)

def get_args():
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument("--test_file", type=str, default="condaqa_test.json")
    parser.add_argument("--model_name", type=str)
    parser.add_argument("--model_type", type=str, choices=["openai", "huggingface", "deepseek", "claude", "gemini"])
    parser.add_argument("--output_dir", type=str, default="./")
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
