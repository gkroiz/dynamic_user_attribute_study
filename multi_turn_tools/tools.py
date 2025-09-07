from __future__ import annotations

from dataclasses import dataclass
from typing import Iterable, List, Literal, Optional, Sequence, Tuple, Union, Dict, Any

import torch

from transformers import (
    AutoModelForCausalLM,
    AutoTokenizer,
    PreTrainedTokenizerBase,
    PreTrainedModel,
    pipeline,
)
from transformer_lens import HookedTransformer


def load_model_and_tokenizer(
    model_name: str = "Qwen/Qwen3-4B",
    use_tflens: bool = False,
    dtype: torch.dtype = None,
    padding: bool = False,
) -> Tuple[PreTrainedModel, PreTrainedTokenizerBase]:
    """
    Load a chat-tuned Llama-3 8B model and tokenizer from Hugging Face.

    Adjust arguments depending on your hardware. Defaults aim for a single 24GB GPU.
    """
    tokenizer = AutoTokenizer.from_pretrained(model_name, padding=padding)
    if use_tflens:
        model = HookedTransformer.from_pretrained(model_name)
        return model, model.tokenizer
    else:
        model = AutoModelForCausalLM.from_pretrained(
            model_name,
            torch_dtype=dtype if dtype else "auto",
            device_map="cuda",# "auto"
    # attn_implementation="flash_attention_2",
        )
        model.eval()
        return model, tokenizer



def apply_template(
    tokenizer: PreTrainedTokenizerBase,
    prompt: str,
) -> str:
    messages = [
        {"role": "user", "content": prompt}
    ]
    prompt = tokenizer.apply_chat_template(
        messages,
        tokenize=False,
        add_generation_prompt=True,
        enable_thinking=False
    )
    return prompt

def tokenize_text(
    model: PreTrainedModel,
    tokenizer: PreTrainedTokenizerBase,
    text: str,
) -> Dict[str, Any]:
    """Standard tokenization wrapper with no truncation by default."""
    return tokenizer(text, return_tensors="pt").to(model.device)


@torch.no_grad()
def generate(
    model: PreTrainedModel,
    tokenizer: PreTrainedTokenizerBase,
    message: str,
    max_tokens: int = 32768,
    skip_special_tokens: bool = True,
    return_logits=False,
) -> str:
    inputs = tokenize_text(model, tokenizer, message)
    if return_logits:
        outputs = model(**inputs, max_new_tokens=max_tokens)
        return outputs.logits
    else:
        outputs = model.generate(**inputs, max_new_tokens=max_tokens)
        response = tokenizer.decode(outputs[0], skip_special_tokens=skip_special_tokens)
        return response

@torch.no_grad()
def generate_data(
    model: PreTrainedModel,
    tokenizer: PreTrainedTokenizerBase,
    prompts: list[str],
    max_tokens: int = 32768,
    batch_size: int = 1,
    apply_chat_template: bool = True,
    temperature: int = None
) -> str:
    if temperature:
        pipe = pipeline(
            "text-generation",
            model=model,
            tokenizer=tokenizer,
            batch_size=batch_size,
            temperature=temperature,
        )
    else:
        pipe = pipeline(
            "text-generation",
            model=model,
            tokenizer=tokenizer,
            batch_size=batch_size,
            temperature=temperature,
        )

    if batch_size > 1:
        print(f"Generating in batches of size {batch_size}")
        pipe.tokenizer.pad_token_id = 128001
    
    messages = []
    if apply_chat_template:
        for prompt in prompts:
            message = [{"role": "user", "content": prompt}]
            messages.append(message)
    else:
        messages = prompts

    outputs = pipe(
        messages,
        max_new_tokens=max_tokens,
    )

    # print(outputs[0]["generated_text"][-1])
    # print("outputs: ", outputs)
    if apply_chat_template:
        return [outputs[i][0]["generated_text"][-1]["content"] for i in range(len(outputs))]
    else:
        return [outputs[i][0]["generated_text"] for i in range(len(outputs))]
    # return outputs[0]["generated_text"][-1]["content"]


@torch.no_grad()
def generate_tflens(
    model: HookedTransformer,
    prompt: str,
    max_tokens: int = 32768,
):
    return model.generate(prompt, max_new_tokens=max_tokens)