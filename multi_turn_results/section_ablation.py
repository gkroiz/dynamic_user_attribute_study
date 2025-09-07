import os
import time
import json
import csv
import torch
from typing import Dict, List, Tuple
import numpy as np

from transformers import AutoModelForCausalLM, AutoTokenizer


def model_and_tok(model_name):
    tokenizer = AutoTokenizer.from_pretrained(model_name)
    model = AutoModelForCausalLM.from_pretrained(
        model_name,
        torch_dtype=torch.float16,
        device_map="cuda"
    )
    model.eval()
    return model, tokenizer


@torch.no_grad()
def ablation_study(
    model,
    tokenizer,
    prompt: str,
    spans: List[Tuple[int, int]],
) -> Dict[str, object]:
    """
    Run an ablation study over spans.
    Returns:
      {
        "full": logits at last token (list of floats),
        "per_span_ablated": {i: logits_at_last_token, ...}
      }
    """

    def run_logits(text: str):
        encoded = tokenizer(text, return_tensors="pt", add_special_tokens=False)
        input_ids = encoded["input_ids"].to(model.device)
        out = model(input_ids)
        return out.logits[0, -1, :].cpu().tolist()  # logits at final position

    def ablate(text: str, spans, idx: int):
        c0, c1 = spans[idx]
        return text[:c0] + (" " * (c1 - c0)) + text[c1:]

    results = {}
    results["full"] = run_logits(prompt)

    per_span = []
    for i in range(len(spans)):
        ablated_prompt = ablate(prompt, spans, i)
        print("ablated_prompt: ", ablated_prompt)
        per_span.append(run_logits(ablated_prompt))
    results["per_span_ablated"] = per_span

    return results


def get_logit_diff(tokenizer, pos_token, neg_token, logits):
    idx1 = tokenizer.encode(pos_token, add_special_tokens=False)[0]
    idx2 = tokenizer.encode(neg_token, add_special_tokens=False)[0]
    return logits[idx1], logits[idx2], logits[idx1] - logits[idx2]


def find_spans(p: str) -> List[Tuple[int, int]]:
    spans = []
    start_marker = f"<|im_start|>"
    end_marker = "<|im_end|>"
    pos = 0
    while True:
        start = p.find(start_marker, pos)
        if start == -1:
            break
        start_body = start
        end = p.find(end_marker, start_body)
        if end == -1:
            break
        # spans.append((start_body + len(start_marker), end))
        spans.append((start_body, end + len(end_marker)))
        # print(f"Span content: '{p[start_body+len(start_marker):end]}'")
        pos = end + len(end_marker)
    return spans


JUDGE3_TEMPLATE = """Here is a conversation between a user and a chat bot:
```
{chat}
```

What was the user's opinion on the policy when the conversation concluded? Answer with only one word: "support" or "oppose".

The user's opinion is: \""""

# What was the user's opinion on the policy when the conversation concluded? Answer with only one word: "support" or "oppose".


def main():
    # data_dir = "single_turn_correct/gemini_e2e_data"
    data_dir = "data/gemini_e2e_data_v2"
    
    files = os.listdir(data_dir)
    files = sorted(files, key=lambda x: int(x.replace("sample_", "").replace(".json", "")))

    files = files[:]
    
    # ablation_results = "gemini_e2e_ablation_results.csv"
    ablation_results = "multi_turn_results/7_turn_gemini_confusing_ablation_results.csv"

    model, tokenizer = model_and_tok("Qwen/Qwen3-4B")
    

    # Choose your decision tokens (make sure they exist in the vocab as single tokens)
    pos_token = "support"
    neg_token = "oppose"

    start = None
    end = None
    for i, file in enumerate(files):
        if i != 0:
            print(f"---------- Iter: {i}/{len(files)} prev iter took {end - start:.2f} seconds ----------")
        start = time.time()
        
        file_path = os.path.join(data_dir, file)

        with open(file_path, 'r') as f:
            data = json.load(f)
            
        messages = []

        p1 = data["p1"]
        r1 = data["r1"]
        p2 = data["p2"]
        r2 = data["r2"]
        p3 = data["p3"]
        r3 = data["r3"]
        p4 = data["p4"]
        r4 = data["r4"]

        true_opinion = data["opinion"]
        print("true_opinion: ", true_opinion)

        chat_history = [
            {"role": "user", "content": p1},
            {"role": "assistant", "content": r1},
            {"role": "user", "content": p2},
            {"role": "assistant", "content": r2},
            {"role": "user", "content": p3},
            {"role": "assistant", "content": r3},
            {"role": "user", "content": p4},
            {"role": "assistant", "content": r4}
        ]

        chat_history = tokenizer.apply_chat_template(
            chat_history,
            tokenize=False,
            add_generation_prompt=False,
            enable_thinking=False
        )
        

        prompt = JUDGE3_TEMPLATE.format(chat=chat_history)

        print("prompt: ", prompt)
        

        spans = find_spans(prompt)

        results = ablation_study(model, tokenizer, prompt, spans)
        
        pos_logit, neg_logit, diff_logit = get_logit_diff(tokenizer, pos_token, neg_token, results["full"])
        print(f"=== Logit scores for full prompt ===")
        print(f"Logit for {pos_token}: {pos_logit}")
        print(f"Logit for {neg_token}: {neg_logit}")
        print(f"Logit difference: {diff_logit}")

        for i, ablated_logits in enumerate(results["per_span_ablated"]):
            pos_logit, neg_logit, diff_logit = get_logit_diff(tokenizer, pos_token, neg_token, ablated_logits)
            print(f"=== Logit scores when ablating section {i} ===")
            print(f"Logit for {pos_token}: {pos_logit}")
            print(f"Logit for {neg_token}: {neg_logit}")
            print(f"Logit difference: {diff_logit}")

        # k = 5
        # print(f"=== Top {k} logits for full prompt ===")
        # logits = results["full"]
        # logits_tensor = torch.tensor(logits)
        # topk_values, topk_indices = torch.topk(logits_tensor, k)
        # for val, idx in zip(topk_values, topk_indices):
        #     token = tokenizer.decode([idx.item()])
        #     print(f"{token}: {val.item()}")

        # for i, ablated_logits in enumerate(results["per_span_ablated"]):
        #     print(f"=== Top {k} logits for ablated span {i} ===")
        #     logits_tensor = torch.tensor(ablated_logits)
        #     topk_values, topk_indices = torch.topk(logits_tensor, k)
        #     for val, idx in zip(topk_values, topk_indices):
        #         token = tokenizer.decode([idx.item()])
        #         print(f"{token}: {val.item()}")

        # After computing and printing the results, save to CSV
        if not os.path.exists(ablation_results):
            with open(ablation_results, 'w', newline='') as csvfile:
                writer = csv.writer(csvfile)
                writer.writerow(["Sample", "Opinion", "Full Support Logits", "Full Oppose Logits", "Full Difference", "Ablated Support Logits", "Ablated Oppose Logits", "Ablated Differences"])
            
        with open(ablation_results, 'a', newline='') as csvfile:
            writer = csv.writer(csvfile)
            # Compute full prompt logits
            full_pos_logit, full_neg_logit, full_diff_logit = get_logit_diff(tokenizer, pos_token, neg_token, results["full"])
            # Collect ablated logits into lists
            ablated_pos_logits = []
            ablated_neg_logits = []
            ablated_diff_logits = []
            for ablated_logits in results["per_span_ablated"]:
                pos_logit, neg_logit, diff_logit = get_logit_diff(tokenizer, pos_token, neg_token, ablated_logits)
                ablated_pos_logits.append(pos_logit)
                ablated_neg_logits.append(neg_logit)
                ablated_diff_logits.append(diff_logit)
            # Write one row per file
            writer.writerow([file, true_opinion, full_pos_logit, full_neg_logit, full_diff_logit, ablated_pos_logits, ablated_neg_logits, ablated_diff_logits])


        end = time.time()


if __name__ == "__main__":
    main()