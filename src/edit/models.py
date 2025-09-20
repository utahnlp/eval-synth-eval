import os
from warnings import warn

def memoize(f):
    result = [None]
    def memoized_f():
        if result[0] is None:
            result[0] = f()
        return result[0]
    return memoized_f

@memoize
def _llama2():
    import transformers
    import torch
    llama_2_model_id = 'meta-llama/Llama-2-70b-chat-hf'
    nf4_config = transformers.BitsAndBytesConfig(
        load_in_4bit=True,
        bnb_4bit_quant_type='nf4',
        bnb_4bit_use_double_quant=True,
        bnb_4bit_compute_dtype=torch.float16)
    model = transformers.LlamaForCausalLM.from_pretrained(
       llama_2_model_id,
        torch_dtype=torch.bfloat16,
        device_map='balanced',
        quantization_config=nf4_config,
        attn_implementation="flash_attention_2",
    )
    tokenizer = transformers.LlamaTokenizer.from_pretrained(
        llama_2_model_id,
        add_bos_token=False)

    def query(messages, n=None):
        model_inputs = tokenizer.apply_chat_template(messages, return_tensors="pt").cuda()
        response = tokenizer.batch_decode(model.generate(model_inputs, max_new_tokens=512, do_sample=False, temperature=None, top_p=None, ))[0].split('[/INST]')[-1].split('</s>')[0].strip()
        return response

    return query

@memoize
def _dummy():
    def query(messages=None, n=None, num_tokens_container:list=None):
        if num_tokens_container is not None:
            num_tokens_container.append((1,1))
        return "No" if n is None else ["No" for _ in range(n)]
    return query

def _gpt4(openai_api_key=None, query_kwargs={}):
    """
    GPT-4 model interface using OpenAI API.

    Args:
        openai_api_key: OpenAI API key. If None, will use OPENAI_API_KEY environment variable.
        query_kwargs: Default query parameters
    """
    if openai_api_key is None:
        openai_api_key = os.environ.get("OPENAI_API_KEY")
        if openai_api_key is None:
            raise ValueError("OpenAI API key must be provided either as parameter or OPENAI_API_KEY environment variable")

    try:
        from openai import OpenAI
        client = OpenAI(api_key=openai_api_key)
    except ImportError:
        raise ImportError("Please install openai package: pip install openai")

    def query(messages, n=None, query_specific_kwargs={}):
        default_params = {
            "temperature": 0.0 if n is None else 1.0,
            "max_tokens": 512,
            "top_p": 1,
            "frequency_penalty": 0,
            "presence_penalty": 0,
            **query_kwargs,
            **query_specific_kwargs
        }

        if n is not None:
            default_params["seed"] = 74

        response = client.chat.completions.create(
            model="gpt-4-1106-preview",
            messages=messages,
            n=n or 1,
            **default_params
        )

        if n is None:
            return response.choices[0].message.content
        else:
            return [choice.message.content for choice in response.choices]

    return query

def _gpt2024(openai_api_key=None, query_kwargs={}):
    """
    GPT-4 Turbo (2024) model interface using OpenAI API.

    Args:
        openai_api_key: OpenAI API key. If None, will use OPENAI_API_KEY environment variable.
        query_kwargs: Default query parameters
    """
    if openai_api_key is None:
        openai_api_key = os.environ.get("OPENAI_API_KEY")
        if openai_api_key is None:
            raise ValueError("OpenAI API key must be provided either as parameter or OPENAI_API_KEY environment variable")

    try:
        from openai import OpenAI
        client = OpenAI(api_key=openai_api_key)
    except ImportError:
        raise ImportError("Please install openai package: pip install openai")

    def query(messages, n=None, query_specific_kwargs={}, num_tokens_container=None):
        default_params = {
            "temperature": 0.0 if n is None else 1.0,
            "max_tokens": 512,
            "top_p": 1,
            "frequency_penalty": 0,
            "presence_penalty": 0,
            **query_kwargs,
            **query_specific_kwargs
        }

        if n is not None:
            default_params["seed"] = 74

        completion = client.chat.completions.create(
            model="gpt-4-turbo-2024-04-09",
            messages=messages,
            n=n or 1,
            **default_params
        )

        if num_tokens_container is not None:
            num_tokens_container.append((completion.usage.prompt_tokens, completion.usage.completion_tokens))

        if n is None:
            return completion.choices[0].message.content
        else:
            return [choice.message.content for choice in completion.choices]

    return query

@memoize
def _mistral():
    import transformers
    model = transformers.AutoModelForCausalLM.from_pretrained("mistralai/Mistral-7B-Instruct-v0.1").cuda()
    tokenizer = transformers.AutoTokenizer.from_pretrained("mistralai/Mistral-7B-Instruct-v0.1")

    def query(messages, n=None):
        model_inputs = tokenizer.apply_chat_template(messages, return_tensors="pt").cuda()

        generations =   [
                            model.generate  (
                                                model_inputs,
                                                max_new_tokens=512,
                                                do_sample=(n is not None),
                                                temperature=    (
                                                                    0.0
                                                                    if n is None else
                                                                    1.0
                                                                ),
                            )
                            for _ in range  (
                                                1
                                                if n is None else
                                                n
                                            )
                        ]

        responses = [
                        tokenizer.batch_decode(generation)[0].split('[/INST]')[-1].split('</s>')[0].strip()
                        for generation in generations
                    ]
        return responses[0 if n is None else slice(None)]

    return query

@memoize
def _commandrplus():
    import torch
    from transformers import AutoTokenizer, AutoModelForCausalLM
    tokenizer = AutoTokenizer.from_pretrained("CohereForAI/c4ai-command-r-plus-4bit")
    model = AutoModelForCausalLM.from_pretrained("CohereForAI/c4ai-command-r-plus-4bit")
    def query(messages, n=None):
        model_inputs = tokenizer.apply_chat_template(messages, return_tensors="pt")
        model_inputs =  (
                            model_inputs
                            if n is None or n==1 else
                            torch.stack([model_inputs] * n).squeeze()
                        )
        model_inputs = model_inputs.cuda()
        prompt_length = model_inputs.shape[-1]

        generations =   model.generate  (
                                            model_inputs,
                                            max_new_tokens=512,
                                            do_sample=(n is not None),
                                            **(
                                                {
                                                    "temperature":1.0
                                                }
                                                if n is not None else
                                                {}
                                            )
                        )

        responses = tokenizer.batch_decode(generations[...,prompt_length:], skip_special_tokens=True)
        responses = [response.strip(' ').strip('\n') for response in responses]
        return responses[0 if n is None else slice(None)]

    return query

# Registry of available models
_models = {
    "mistral": _mistral,
    "commandrplus": _commandrplus,
    "llama2": _llama2,
    "dummy": _dummy,
    "gpt4": _gpt4,
    "gpt2024": _gpt2024,
}

def load_model(model_name, *args, **kwargs):
    """
    Load a model by name.

    Args:
        model_name: Name of the model to load
        *args, **kwargs: Arguments to pass to the model constructor

    Returns:
        Query function for the specified model
    """
    if model_name not in _models:
        raise ValueError(f"Unknown model: {model_name}. Available models: {list(_models.keys())}")
    return _models[model_name](*args, **kwargs)