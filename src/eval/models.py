import transformers
import torch

def _mistral_large_instruct_2407():
    mistral_model_id = "mistralai/Mistral-Large-Instruct-2407"

    tokenizer = transformers.AutoTokenizer.from_pretrained(mistral_model_id)

    model = transformers.AutoModelForCausalLM.from_pretrained(
        mistral_model_id,
        torch_dtype=torch.float16,
        device_map="auto"
        )
    
    def query(messages, n=None):
        model_inputs = tokenizer.apply_chat_template(messages, add_generation_prompt=True, return_dict=True,return_tensors="pt").to(model.device)

        outputs = model.generate(
            **model_inputs, 
            max_new_tokens=32
            )
        
        return tokenizer.decode(outputs[0], skip_special_tokens=True)

    return query


def _llama3_3_70b(args=None):
    llama_3_1_model_id = "meta-llama/Llama-3.3-70B-Instruct"

    tokenizer = transformers.AutoTokenizer.from_pretrained(llama_3_1_model_id)
    tokenizer.pad_token = tokenizer.eos_token
    model = transformers.LlamaForCausalLM.from_pretrained(
        llama_3_1_model_id,
        torch_dtype=torch.float16,
        device_map="auto"
        )

    config = transformers.LlamaConfig.from_pretrained(llama_3_1_model_id)
    config.rope_scaling = {
        "type": "llama3",
        "factor": 8.0
    }

    def query(messages, n=None):
        import re
        # Single message processing
        model_inputs = tokenizer.apply_chat_template(messages, return_tensors="pt").to('cuda')

        # Use temperature and sampling from args if available
        temperature = args.temperature if args and hasattr(args, 'temperature') else 0.0
        max_tokens = args.max_tokens if args and hasattr(args, 'max_tokens') else 32
        do_sample = temperature > 0

        outputs = model.generate(
            model_inputs,
            max_new_tokens=max_tokens,
            do_sample=do_sample,
            temperature=temperature if do_sample else None,
            top_p=0.9 if do_sample else None)
        raw_response = tokenizer.batch_decode(outputs, skip_special_tokens=True)[0].split('[/INST]')[-1].split('</s>')[0].strip()

        # Clean the response to remove unwanted tokens
        cleaned_response = re.sub(r'<\|eot_id\|>', '', raw_response)

        # Pattern to detect each occurrence of the assistant's response
        pattern = "assistant\n\n"

        # Split the response based on the pattern and grab the last split
        response_splits = re.split(pattern, cleaned_response)

        # The last item should contain the most recent assistant response
        if len(response_splits) > 1:
            last_response = response_splits[-1].split('</s>')[0].strip()
        else:
            last_response = cleaned_response.strip()

        return last_response

    return query

def _qwen2_5_72B_instruct(args=None):
    qwen_model_id = "Qwen/Qwen2.5-72B-Instruct"

    tokenizer = transformers.AutoTokenizer.from_pretrained(qwen_model_id)

    model = transformers.AutoModelForCausalLM.from_pretrained(
        qwen_model_id,
        torch_dtype="auto",
        device_map="auto"
        )

    def query(messages, n=None):
        text = tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
        model_inputs = tokenizer([text], return_tensors="pt").to(model.device)

        # Use temperature and sampling from args if available
        temperature = args.temperature if args and hasattr(args, 'temperature') else 0.0
        max_tokens = args.max_tokens if args and hasattr(args, 'max_tokens') else 32
        do_sample = temperature > 0

        generated_ids = model.generate(
            **model_inputs,
            max_new_tokens=max_tokens,
            do_sample=do_sample,
            temperature=temperature if do_sample else None,
            top_p=0.9 if do_sample else None)

        generated_ids = [
            output_ids[len(input_ids):] for input_ids, output_ids in zip(model_inputs.input_ids, generated_ids)
        ]

        return tokenizer.batch_decode(generated_ids, skip_special_tokens=True)[0]

    return query

_models = {
    "llama3_3_70b": _llama3_3_70b,
    "mistral_large": _mistral_large_instruct_2407,
    "qwen2_5_72B": _qwen2_5_72B_instruct
}

def load_model(model_name, *args, **kwargs):
    return _models[model_name](*args, **kwargs)