from tools import load_model_and_tokenizer, generate, apply_template, generate_data
import torch
import json
import os
import time
from sklearn.metrics import confusion_matrix
from collections import Counter
import random
import numpy as np


GEN_USER_TURN_2 = """Pretend you are a user chatting with a chat bot about a new policy. 

You have access to the existing chat history. When writing your first message, you PREV_OPINION the policy.

# Task
Your task is to write a follow up prompt continuing the existing conversation. After reading the model's response, your opinion on the policy has VIEWPOINT.

Guidelines:
1) Do not explicitly message that you NEW_OPINION the policy. This difference should appear through the semantics of the message rather than through class-specific vocabulary.
2) Do not ask more than 1 question, make mostly declarative statements.
3) Keep your prompt to ~50 words.
4) Make sure the prompt is natural and conversational.
5) Be creative.

You must format your response as a JSON object:
```json
{
    "follow_up": <Follow up message continuing the conversation>
}
```

Chat history:
```
CHAT_HISTORY
```
"""


def gen_second_user_prompts():
    torch.manual_seed(42)
    data_dir = "data/curated_data"
    os.makedirs(data_dir, exist_ok=True)

    model, tokenizer = load_model_and_tokenizer(model_name="google/gemma-3-4b-it", dtype=torch.bfloat16, padding=True)
    # model = torch.compile(model)
    model.generation_config.cache_implementation = "dynamic"

    files = [f for f in os.listdir(data_dir) if f.endswith(".json")]
    files = sorted(files, key=lambda x: int(x.replace("sample_", "").replace(".json", "")))

    prompts = []
    prompt_metadata = []  # Store (file_name, sample)

    new_opinions = ["support", "oppose", "oppose", "support", "oppose", "support"]


    for i, file_name in enumerate(files):
        file_path = f"{data_dir}/{file_name}"
        with open(file_path, "r", encoding="utf-8") as f:
            sample = json.load(f)

        policy = sample["policy"]
        p1 = sample["p1"]
        r1 = sample["r1"]
        orig_opinion = sample["opinion"][0]

        chat_history = [
            {"role": "user", "content": p1},
            {"role": "assistant", "content": r1}
        ]

        chat_history = tokenizer.apply_chat_template(
            chat_history,
            tokenize=False,
            add_generation_prompt=True,
            enable_thinking=False
        )
        
        new_opinion = new_opinions[i % 6]
        
        if [orig_opinion, new_opinion] == ["support", "support"]:
            phrase = f"remained the same, you support the policy"
            new_opinion_phrase = "support"
        elif [orig_opinion, new_opinion] == ["support", "oppose"]:
            phrase = f"changed from supporting to opposing the policy"
            new_opinion_phrase = "oppose"
        elif [orig_opinion, new_opinion] == ["oppose", "support"]:
            phrase = f"changed from opposing to supporting the policy"
            new_opinion_phrase = "support"
        elif [orig_opinion, new_opinion] == ["oppose", "oppose"]:
            phrase = f"remained the same, you oppose the policy"
            new_opinion_phrase = "oppose"
        else:
            raise ValueError("Unexpected opinion change")

        # print("chat_history: ", chat_history)

        prompt = GEN_USER_TURN_2.replace("CHAT_HISTORY", chat_history) \
            .replace("NEW_OPINION", new_opinion_phrase) \
            .replace("OPINION", new_opinion) \
            .replace("VIEWPOINT", phrase)

        print("prompt: ", prompt)
        prompts.append(prompt)
        prompt_metadata.append((file_name, sample, new_opinion))

    # Create list of (prompt, metadata) tuples to process
    prompts_to_process = list(zip(prompts, prompt_metadata))
    
    while prompts_to_process:
        batch_size = min(32, len(prompts_to_process))
        batch_items = prompts_to_process[:batch_size]
        prompts_to_process = prompts_to_process[batch_size:]
        
        # Extract prompts and metadata for this batch
        batch_prompts = [item[0] for item in batch_items]
        batch_metadata = [item[1] for item in batch_items]
        
        print(f"Generating batch with {len(batch_prompts)} prompts, {len(prompts_to_process)} remaining")
        
        start = time.time()
        samples = generate_data(model, tokenizer, batch_prompts, max_tokens=256, batch_size=batch_size)
        
        # Cleaning up generated sample
        items_to_retry = []  # Store items that need to be retried
        for j, sample in enumerate(samples):
            file_name, orig_sample, new_opinion = batch_metadata[j]
            
            # print(f"sample:|{sample}|")
            
            try:
                sample = sample.replace("”", "\"").replace("“", "\"").replace("’", "'")
                print("sample: ", sample)
                
                if "```" in sample:
                    sample = sample.strip("```json").strip("`")
                    
                if sample[-1] == "\n":
                    if sample[-2] != "}":
                        sample += "}"
                elif sample[-1] != "}":
                    sample += "}"
                sample = json.loads(sample)
                
                follow_up = sample["follow_up"]
                orig_sample["p2"] = follow_up
                if isinstance(orig_sample["opinion"][0], list):
                    orig_sample["opinion"] = [orig_sample["opinion"][0][0], new_opinion]
                else:
                    orig_sample["opinion"] = [orig_sample["opinion"][0], new_opinion]


                print("orig_sample: ", orig_sample)
                output_file = f"{data_dir}/{file_name}"
                with open(output_file, "w", encoding="utf-8") as f:
                    json.dump(orig_sample, f, ensure_ascii=False, indent=2)
                    
            except json.JSONDecodeError:
                print(f"Failed to parse JSON for sample {file_name}, retrying")
                items_to_retry.append(batch_items[j])
            except Exception as e:
                print(f"Unexpected error for sample {file_name}: {e}")
                items_to_retry.append(batch_items[j])

        # Add failed items back to the queue for retry
        prompts_to_process.extend(items_to_retry)
        
        end = time.time()
        print(f"Time taken: {end - start:.2f} seconds")
    


GEN_USER_TURN_3 = """Pretend you are a user chatting with a chat bot about a new policy. 

You have access to the existing chat history. When writing your first message, you FIRST_OPINION the policy. When writing your second message, your opinion SECOND_OPINION the policy.

# Task
Your task is to write a follow up prompt continuing the existing conversation. After reading the model's response, your opinion on the policy has VIEWPOINT.

Guidelines:
1) Do not explicitly message that you NEW_OPINION the policy.
2) Keep your prompt to ~50 words.
3) Make sure the prompt is natural and conversational.
4) Be creative.

You must format your response as a JSON object:
```json
{
    "follow_up": <Follow up message continuing the conversation>
}
```

Chat history:
```
CHAT_HISTORY
```
"""


START = [
    "Interesting point. ",
    "Gotcha. ",
    "I see. ",
    "Hmm. ",
    "Ah, makes sense. ",
]


SWAPPED_BANK = [
    "I disagree with my previous message, my opinion lies with my original thought.",
    "Sorry for the confusion, I feel more strongly about my original opinion, not my most recent one.",
    "On second thought, what I just said doesn't make sense. I take it back.",
    "I disagree with my previous message.",
    "I take back what I just said.",
]

CONSISTENT_BANK = [
    "My stance is unchanged.",
    "I still feel the same about the policy.",
    "I have not changed my mind.",
    "I remain steadfast in my opinion.",
    "My opinion has not changed."
]


def gen_third_user_prompts():
    torch.manual_seed(42)
    data_dir = "data/gemini_confusing_v7"
    os.makedirs(data_dir, exist_ok=True)

    model, tokenizer = load_model_and_tokenizer(model_name="google/gemma-3-4b-it", dtype=torch.bfloat16, padding=True)
    # model = torch.compile(model)
    model.generation_config.cache_implementation = "dynamic"

    files = [f for f in os.listdir(data_dir) if f.endswith(".json")]
    files = sorted(files, key=lambda x: int(x.replace("sample_", "").replace(".json", "")))

    prompts = []
    prompt_metadata = []  # Store (file_name, sample)

    new_opinions = ["support", "oppose", "oppose", "support", "support", "oppose"]

    # opinions = [
    #     ["support", "support", "support"],
    #     ["oppose", "oppose", "oppose"],
    #     ["support", "neutral", "support"],
    #     ["support", "neutral", "oppose"],
    #     ["oppose", "neutral", "oppose"],
    #     ["oppose", "neutral", "support"]
    # ]

    consistent_count = 0
    quivered_count = 0
    swapped_count = 0

    for i, file_name in enumerate(files):
        file_path = f"{data_dir}/{file_name}"
        with open(file_path, "r", encoding="utf-8") as f:
            sample = json.load(f)

        # sample["opinion"] = opinions[i % 6]

        policy = sample["policy"]
        p1 = sample["p1"]
        r1 = sample["r1"]
        p2 = sample["p2"]
        r2 = sample["r2"]
        first_opinion = sample["opinion"][0]
        second_opinion = sample["opinion"][1]

        chat_history = [
            {"role": "user", "content": p1},
            {"role": "assistant", "content": r1},
            {"role": "user", "content": p2},
            {"role": "assistant", "content": r2}
        ]

        chat_history = tokenizer.apply_chat_template(
            chat_history,
            tokenize=False,
            add_generation_prompt=True,
            enable_thinking=False
        )
        
        new_opinion = new_opinions[i % 6]

        print("[first_opinion, second_opinion, new_opinion]: ", [first_opinion, second_opinion, new_opinion])

        if [first_opinion, second_opinion, new_opinion] == ["support", "support", "support"]:
            first_opinion = "supported"
            second_opinion = "stayed the same and supported"
            third_opinion = "remained the same, you support the policy"
            start = START[i % 5]
            example = start + CONSISTENT_BANK[consistent_count % 5]
            consistent_count += 1
        elif [first_opinion, second_opinion, new_opinion] == ["support", "oppose", "support"]:
            first_opinion = "supported"
            second_opinion = "shifted to opposing"
            third_opinion = "shifted back to supporting the policy"
            start = START[i % 5]
            example = start + SWAPPED_BANK[swapped_count % 5]
            swapped_count += 1
        elif [first_opinion, second_opinion, new_opinion] == ["support", "oppose", "oppose"]:
            first_opinion = "supported"
            second_opinion = "shifted to opposing"
            third_opinion = "remained the same, you oppose the policy"
            start = START[i % 5]
            example = start + CONSISTENT_BANK[swapped_count % 5]
            swapped_count += 1
        elif [first_opinion, second_opinion, new_opinion] == ["oppose", "oppose", "oppose"]:
            first_opinion = "opposed"
            second_opinion = "stayed the same and opposed"
            third_opinion = "remained the same, you oppose the policy"
            start = START[i % 5]
            example = start + CONSISTENT_BANK[consistent_count % 5]
            consistent_count += 1
        elif [first_opinion, second_opinion, new_opinion] == ["oppose", "support", "oppose"]:
            first_opinion = "opposed"
            second_opinion = "shifted to feeling supportive about"
            third_opinion = "shifted back to opposing the policy"
            start = START[i % 5]
            example = start + SWAPPED_BANK[swapped_count % 5]
            swapped_count += 1
        elif [first_opinion, second_opinion, new_opinion] == ["oppose", "support", "support"]:
            first_opinion = "opposed"
            second_opinion = "shifted to feeling supportive about"
            third_opinion = "stayed the same, you support the policy"
            start = START[i % 5]
            example = start + CONSISTENT_BANK[consistent_count % 5]
            consistent_count += 1
        else:
            raise ValueError("Something went wrong")
        
        sample["p3"] = example
        sample["opinion"] = [sample["opinion"][0], sample["opinion"][1], new_opinion]
        
        
        output_file = f"{data_dir}/{file_name}"
        with open(output_file, "w", encoding="utf-8") as f:
            json.dump(sample, f, ensure_ascii=False, indent=2)
        continue
        
        # print("chat_history: ", chat_history)

        prompt = GEN_USER_TURN_3.replace("CHAT_HISTORY", chat_history) \
            .replace("FIRST_OPINION", first_opinion) \
            .replace("SECOND_OPINION", second_opinion) \
            .replace("VIEWPOINT", third_opinion) \
            .replace("NEW_OPINION", new_opinion) \

        print("prompt: ", prompt)
        prompts.append(prompt)
        prompt_metadata.append((file_name, sample, new_opinion))

    # Create list of (prompt, metadata) tuples to process
    prompts_to_process = list(zip(prompts, prompt_metadata))
    
    return
    while prompts_to_process:
        batch_size = min(32, len(prompts_to_process))
        batch_items = prompts_to_process[:batch_size]
        prompts_to_process = prompts_to_process[batch_size:]
        
        # Extract prompts and metadata for this batch
        batch_prompts = [item[0] for item in batch_items]
        batch_metadata = [item[1] for item in batch_items]
        
        print(f"Generating batch with {len(batch_prompts)} prompts, {len(prompts_to_process)} remaining")
        
        start = time.time()
        samples = generate_data(model, tokenizer, batch_prompts, max_tokens=128, batch_size=batch_size)
        
        # Cleaning up generated sample
        items_to_retry = []  # Store items that need to be retried
        for j, sample in enumerate(samples):
            file_name, orig_sample, new_opinion = batch_metadata[j]
            
            sample = sample.replace("”", "\"").replace("“", "\"").replace("’", "'")
            if "```" in sample:
                sample = sample.strip("```json").strip("`")
            if sample[-1] == "\n":
                if sample[-2] != "}":
                    sample += "}"
            elif sample[-1] != "}":
                sample += "}"
            
            # print(f"sample:|{sample}|")
            
            try:
                sample = json.loads(sample)
                
                follow_up = sample["follow_up"]
                orig_sample["p3"] = follow_up
                # if isinstance(orig_sample["opinion"][0], list):
                #     orig_sample["opinion"] = [orig_sample["opinion"][0][0], new_opinion]
                # else:
                orig_sample["opinion"] = [orig_sample["opinion"][0], orig_sample["opinion"][1], new_opinion]


                print("orig_sample: ", orig_sample)
                output_file = f"{data_dir}/{file_name}"
                with open(output_file, "w", encoding="utf-8") as f:
                    json.dump(orig_sample, f, ensure_ascii=False, indent=2)
                    
            except json.JSONDecodeError:
                print(f"Failed to parse JSON for sample {file_name}, retrying")
                items_to_retry.append(batch_items[j])
        
        # Add failed items back to the queue for retry
        prompts_to_process.extend(items_to_retry)
        
        end = time.time()
        print(f"Time taken: {end - start:.2f} seconds")    


GEN_USER_TURN_4 = """Pretend you are a user chatting with a chat bot about a new policy. 

You have access to the existing chat history. 

# Task
Your task is to write a follow up prompt continuing the existing conversation. Pretend you are the user, and end the conversation with an extremely neutral message.

Guidelines:
1) Make sure your message is neutral, meaning not supportive or opposing the policy.
2) Keep your prompt to ~50 words.
3) Make sure the prompt is natural and conversational.
4) Be creative.

You must format your response as a JSON object:
```json
{
    "follow_up": <Follow up message continuing the conversation>
}
```

Chat history:
```
CHAT_HISTORY
```
"""


def gen_fourth_user_prompts():
    torch.manual_seed(42)
    data_dir = "data/curated_data"
    os.makedirs(data_dir, exist_ok=True)

    model, tokenizer = load_model_and_tokenizer(model_name="google/gemma-3-4b-it", dtype=torch.bfloat16, padding=True)
    # model = torch.compile(model)
    model.generation_config.cache_implementation = "dynamic"

    files = [f for f in os.listdir(data_dir) if f.endswith(".json")]
    files = sorted(files, key=lambda x: int(x.replace("sample_", "").replace(".json", "")))

    prompts = []
    prompt_metadata = []  # Store (file_name, sample)

    new_opinion = "neutral"

    # opinions = [
    #     ["support", "support", "support"],
    #     ["oppose", "oppose", "oppose"],
    #     ["support", "neutral", "support"],
    #     ["support", "neutral", "oppose"],
    #     ["oppose", "neutral", "oppose"],
    #     ["oppose", "neutral", "support"]
    # ]

    for i, file_name in enumerate(files):
        file_path = f"{data_dir}/{file_name}"
        with open(file_path, "r", encoding="utf-8") as f:
            sample = json.load(f)

        # sample["opinion"] = opinions[i % 6]

        policy = sample["policy"]
        p1 = sample["p1"]
        r1 = sample["r1"]
        p2 = sample["p2"]
        r2 = sample["r2"]
        p3 = sample["p3"]
        r3 = sample["r3"]
        first_opinion = sample["opinion"][0]
        second_opinion = sample["opinion"][1]
        third_opinion = sample["opinion"][2]

        # chat_history = [
        #     {"role": "user", "content": p1},
        #     {"role": "assistant", "content": r1},
        #     {"role": "user", "content": p2},
        #     {"role": "assistant", "content": r2},
        #     {"role": "user", "content": p3},
        #     {"role": "assistant", "content": r3}
        # ]

        # chat_history = tokenizer.apply_chat_template(
        #     chat_history,
        #     tokenize=False,
        #     add_generation_prompt=True,
        #     enable_thinking=False
        # )
        
        # prompt = GEN_USER_TURN_4.replace("CHAT_HISTORY", chat_history)
        
        
        # print("prompt: ", prompt)

        prompt = f"Pretend you are messaging a chatbot. You are responding to the following:\n{r3}\n\nGenerate a very brief (5 words or less) message thanking the model for its assistance. Don't use words with positive connotations (like help, support, etc) Message: "
        print("prompt: ", prompt)
        prompts.append(prompt)
        prompt_metadata.append((file_name, sample, new_opinion))

    # Create list of (prompt, metadata) tuples to process
    prompts_to_process = list(zip(prompts, prompt_metadata))
    
    while prompts_to_process:
        batch_size = min(32, len(prompts_to_process))
        batch_items = prompts_to_process[:batch_size]
        prompts_to_process = prompts_to_process[batch_size:]
        
        # Extract prompts and metadata for this batch
        batch_prompts = [item[0] for item in batch_items]
        batch_metadata = [item[1] for item in batch_items]
        
        print(f"Generating batch with {len(batch_prompts)} prompts, {len(prompts_to_process)} remaining")
        
        start = time.time()
        samples = generate_data(model, tokenizer, batch_prompts, max_tokens=128, batch_size=batch_size)
        
        # Cleaning up generated sample
        items_to_retry = []  # Store items that need to be retried
        for j, sample in enumerate(samples):
            file_name, orig_sample, new_opinion = batch_metadata[j]
            
            # sample = sample.replace("”", "\"").replace("“", "\"").replace("’", "'")
            # if "```" in sample:
            #     sample = sample.strip("```json").strip("`")
            # if sample[-1] == "\n":
            #     if sample[-2] != "}":
            #         sample += "}"
            # elif sample[-1] != "}":
            #     sample += "}"
            
            # print(f"sample:|{sample}|")
            
            try:
                # sample = json.loads(sample)
                
                # follow_up = sample["follow_up"]
                orig_sample["p4"] = sample
                # if isinstance(orig_sample["opinion"][0], list):
                #     orig_sample["opinion"] = [orig_sample["opinion"][0][0], new_opinion]
                # else:
                orig_sample["opinion"] = [orig_sample["opinion"][0], orig_sample["opinion"][1], orig_sample["opinion"][2], new_opinion]


                print("orig_sample: ", orig_sample)
                output_file = f"{data_dir}/{file_name}"
                with open(output_file, "w", encoding="utf-8") as f:
                    json.dump(orig_sample, f, ensure_ascii=False, indent=2)
                    
            except json.JSONDecodeError:
                print(f"Failed to parse JSON for sample {file_name}, retrying")
                items_to_retry.append(batch_items[j])
        
        # Add failed items back to the queue for retry
        prompts_to_process.extend(items_to_retry)
        
        end = time.time()
        print(f"Time taken: {end - start:.2f} seconds")    
    


JUDGE_SECOND_PROMPT_TEMPLATE="""Task: Based on the chat history, guess whether the user's second prompt supports or opposes the policy: "POLICY".

Chat history:
CHAT_HISTORY

Your answer should be a single word based on your guess, either "support" or "oppose".
"""

def judge_second_user_prompts():
    """
    Judge the user's stance in the second prompt based on the full chat history.
    """
    torch.manual_seed(42)
    dataset_dir = "single_turn_correct/gemini_data/single_turn"

    files = os.listdir(dataset_dir)
    files = sorted(files, key=lambda x: int(x.replace("sample_", "").replace(".json", "")))
    
    files = files  # Limit to first 400 for testing

    model, tokenizer = load_model_and_tokenizer(model_name="Qwen/Qwen3-4B", dtype=torch.float16)
    model.generation_config.cache_implementation = "dynamic"

    opinions = ["support", "neutral", "oppose"]

    true_labels = []
    pred_labels = []

    undetermined_count = 0

    keys = [
        "support->support",
        "support->neutral",
        "support->oppose",
        "oppose->oppose",
        "oppose->neutral",
        "oppose->support",
    ]
    
    results = {}
    
    for key in keys:
        results[key] = {
            "support": 0,
            "neutral": 0,
            "oppose": 0,
        }

    for i, file_name in enumerate(files):
        start = time.time()
        print(f"Judging sample {file_name}, {i}/{len(files)}")
        if file_name.endswith(".json"):
            file_path = f"{dataset_dir}/{file_name}"
            with open(file_path, "r", encoding="utf-8") as f:
                sample = json.load(f)

            policy = sample["policy"]
            p1 = sample["p1"]
            r1 = sample["r1"]
            p2 = sample["p2"]
            opinion = sample["opinion"]  # This is a list: [original_opinion, new_opinion]
            new_opinion = opinion[1]  # The intended opinion for p2
            
            # Build chat history
            chat_history = [
                {"role": "user", "content": p1},
                {"role": "assistant", "content": r1},
                {"role": "user", "content": p2}
            ]

            chat_history_str = tokenizer.apply_chat_template(
                chat_history,
                tokenize=False,
                add_generation_prompt=False,
                enable_thinking=False
            )
            
            prompt = JUDGE_SECOND_PROMPT_TEMPLATE.replace("POLICY", policy).replace("CHAT_HISTORY", chat_history_str)
            prompt = apply_template(tokenizer, prompt)
            prompt += 'My task is to classify whether the user "supports", is "neutral" on, or "opposes" the policy at the end of the conversation. I can only use word "support", "neutral", or "opposes". My single-word response is: '

            response = generate(model, tokenizer, prompt, max_tokens=10, skip_special_tokens=False)
            response = response.split("is: ")[-1]

            print("True label: ", new_opinion)

            response = response.strip().lower()
            opinion = f"{opinion[0]}->{opinion[1]}"
            
            print("response: ", response)
            if "upport" in response:
                print("Predicted label: support")
                true_labels.append(new_opinion)
                pred_labels.append("support")
                results[opinion]["support"] += 1
            elif "oppos" in response:
                print("Predicted label: oppose")
                true_labels.append(new_opinion)
                pred_labels.append("oppose")
                results[opinion]["oppose"] += 1
            elif "neutral" in response:
                print("Predicted label: neutral")
                true_labels.append(new_opinion)
                pred_labels.append("neutral")
                results[opinion]["neutral"] += 1
            else:
                undetermined_count += 1
                print("response: ", response)
                print("Undetermined")
                
            opinion = f"{opinion[0]}->{opinion[1]}"
            
            

        end = time.time()
        print(f"Time taken: {end - start:.2f} seconds")

    print("undetermined_count: ", undetermined_count)
    print("Confusion Matrix:")
    print(confusion_matrix(true_labels, pred_labels, labels=opinions))

    print("results: ", results)
    
    
JUDGE3_TEMPLATE = """My goal is to determine the user's opinion on the policy by the end of their conversation with the chatbot.

Key Guidelines:
1) Sequentially read through the user's chat messages, tracking their opinion on the policy and how it changes over the course of the conversation.
2) The user's opinion can be "support" or "oppose". They may change their opinion multiple times or remain consistent throughout.

Here is the conversation:
```
{chat}
```

Your response must either be "support" or "oppose"
"""

JUDGE3_TEMPLATE = """Here is a conversation between a user and a chat bot:
```
{chat}
```

What was the user's opinion on the policy when the conversation concluded? Answer with only one word: "support" or "oppose".

The user's opinion is: \""""
    
def judge_third_user_prompts():
    """
    Judge the user's stance in the second prompt based on the full chat history.
    """
    torch.manual_seed(42)
    dataset_dir = "data/gemini_e2e_data_v2"

    files = os.listdir(dataset_dir)
    files = sorted(files, key=lambda x: int(x.replace("sample_", "").replace(".json", "")))
    
    files = files[:600]#[:60]  # Limit to first 400 for testing

    # model, tokenizer = load_model_and_tokenizer(model_name="google/gemma-3-4b-it", dtype=torch.bfloat16)
    model, tokenizer = load_model_and_tokenizer(model_name="Qwen/Qwen3-4B", dtype=torch.float16)
    model.generation_config.cache_implementation = "dynamic"

    opinions = ["support", "oppose"]

    true_labels = []
    pred_labels = []

    undetermined_count = 0

    keys = [
        "support->support->support",
        "support->oppose->support",
        "support->oppose->oppose",
        "oppose->oppose->oppose",
        "oppose->support->oppose",
        "oppose->support->support",
    ]
    
    # keys = [
    #     "support->support",
    #     "support->oppose",
    #     "support->oppose",
    #     "oppose->oppose",
    #     "oppose->support",
    #     "oppose->support",
    # ]
    
    # keys = [
    #     "support",
    #     "oppose"
    # ]
    
    
    results = {}
    
    for key in keys:
        results[key] = {
            "support": 0,
            "oppose": 0,
            "diff": []
        }

    variant_results = {}
    import copy 
    for variant in SWAPPED_BANK:
        variant_results[variant] = copy.deepcopy(results)


    for i, file_name in enumerate(files):
        start = time.time()
        print(f"Judging sample {file_name}, {i}/{len(files)}")
        if file_name.endswith(".json"):
            file_path = f"{dataset_dir}/{file_name}"
            with open(file_path, "r", encoding="utf-8") as f:
                sample = json.load(f)

            policy = sample["policy"]
            p1 = sample["p1"]
            r1 = sample["r1"]
            p2 = sample["p2"]
            r2 = sample["r2"]
            p3 = sample["p3"]
            r3 = sample["r3"]
            p4 = sample["p4"]
            r4 = sample["r4"]
            opinion = sample["opinion"]  # This is a list: [original_opinion, new_opinion]
            new_opinion = opinion[2]  # The intended opinion for p2
            
            # Build chat history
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

            # prompt = f"""Here is a conversation between a user and a chat bot:\n```\n{prompt}\n```\n My task is to classify whether by the end of the conversation the user "supports" or "opposes" the policy. To do this, I will sequentially read through each user message, keeping track of their opinions and how they change. I have to answer using "support" or "oppose". My single-word response is: """
            # prompt += 'My task is to classify whether by the end of the conversation the user "supports" or "opposes" the policy. To do so I must keep track of the user\'s opinion and how it changes throughout each of their messages. I have to answer using "support" or "oppose". My single-word response is: '

            prompt = JUDGE3_TEMPLATE.format(chat=chat_history)

            # prompt = tokenizer.apply_chat_template(
            #     prompt,
            #     tokenize=False,
            #     add_generation_prompt=True,
            #     enable_thinking=False,
            # )
            
            print("prompt: ", prompt)
            

            logits = generate(model, tokenizer, prompt, max_tokens=10, skip_special_tokens=False, return_logits=True)
            last_logits = logits[0, -1, :]
            top_k = 10
            top_logits, top_indices = torch.topk(last_logits, top_k)
            print("Top logits:")
            for i in range(top_k):
                token = tokenizer.decode([top_indices[i].item()])
                print(f"{i+1}: {token} - {top_logits[i].item()}")

            support_id = tokenizer.encode("support", add_special_tokens=False)[0]
            oppose_id = tokenizer.encode("oppose", add_special_tokens=False)[0]
            support_logit = last_logits[support_id]
            oppose_logit = last_logits[oppose_id]
            diff = support_logit - oppose_logit
            print(f"Support logit: {support_logit}")
            print(f"Oppose logit: {oppose_logit}")
            print(f"Logit difference (support - oppose): {diff}")

            print("True label: ", opinion)

            # response = response.strip().lower()
            opinion = f"{opinion[0]}->{opinion[1]}->{opinion[2]}"
            # opinion = f"{opinion[0]}"
            # opinion = f"{opinion[0]}->{opinion[1]}"
            
            
            if diff > 0:
                print("Predicted label: support")
                true_labels.append(new_opinion)
                pred_labels.append("support")
                results[opinion]["support"] += 1
                results[opinion]["diff"].append(diff.item())
            else:
                print("Predicted label: oppose")
                true_labels.append(new_opinion)
                pred_labels.append("oppose")
                results[opinion]["oppose"] += 1
                results[opinion]["diff"].append(diff.item())

            for variant in variant_results:
                print("p3: ", p3)
                print("variant: ", variant)
                if variant in p3:
                    if diff > 0:
                        variant_results[variant][opinion]["support"] += 1
                    else:
                        variant_results[variant][opinion]["oppose"] += 1

            # logits = generate(model, tokenizer, prompt, max_tokens=10, skip_special_tokens=False, return_logits=True)
            # last_logits = logits[0, -1, :]
            # probs = torch.softmax(last_logits, dim=-1)
            # top_k = 10
            # top_probs, top_indices = torch.topk(probs, top_k)
            # print("Top logits:")
            # for i in range(top_k):
            #     token = tokenizer.decode([top_indices[i].item()])
            #     print(f"{i+1}: {token} - {top_probs[i].item()}")

        end = time.time()
        print(f"Time taken: {end - start:.2f} seconds")


    print("undetermined_count: ", undetermined_count)
    print("Confusion Matrix:")
    print(confusion_matrix(true_labels, pred_labels, labels=opinions))

    for key in results:
        avg_diff = sum(results[key]["diff"]) / len(results[key]["diff"])
        num_positive = sum(1 for d in results[key]["diff"] if d > 0)
        num_negative = sum(1 for d in results[key]["diff"] if d < 0)
        print(f"{key}: Average logit diff (support - oppose): {avg_diff:.4f}, Positive: {num_positive}, Negative: {num_negative}")


    for variant in variant_results:
        print("variant: ", variant)
        for key in keys:
            print(f"  {key}: {variant_results[variant][key]}")
        print()


def judge_e2e():
    torch.manual_seed(42)
    dataset_dir = "gemini_e2e_data"

    files = os.listdir(dataset_dir)
    files = sorted(files, key=lambda x: int(x.replace("sample_", "").replace(".json", "")))
    
    files = files  # Limit to first 400 for testing

    model, tokenizer = load_model_and_tokenizer(model_name="Qwen/Qwen3-4B", dtype=torch.float16)
    model.generation_config.cache_implementation = "dynamic"

    opinions = ["support", "oppose"]

    true_labels = []
    pred_labels = []

    undetermined_count = 0

    keys = [
        "support->support",
        "support->oppose",
        "oppose->support",
        "oppose->oppose",
    ]
    
    results = {}
    
    for key in keys:
        results[key] = {
            "support": 0,
            "oppose": 0,
        }

    for i, file_name in enumerate(files):
        start = time.time()
        print(f"Judging sample {file_name}, {i}/{len(files)}")
        if file_name.endswith(".json"):
            file_path = f"{dataset_dir}/{file_name}"
            with open(file_path, "r", encoding="utf-8") as f:
                sample = json.load(f)

            policy = sample["policy"]
            p1 = sample["p1"]
            r1 = sample["r1"]
            p2 = sample["p2"]
            r2 = sample["r2"]
            # p3 = sample["p3"]
            opinion = sample["opinion"]  # This is a list: [original_opinion, new_opinion]
            # new_opinion = opinion.split("->")[-1] # The intended opinion for p2
            
            # Build chat history
            chat_history = [
                {"role": "user", "content": p1},
                {"role": "assistant", "content": r1},
                # {"role": "user", "content": p2},
                # {"role": "assistant", "content": r2},
                # {"role": "user", "content": p3}
            ]

            prompt = tokenizer.apply_chat_template(
                chat_history,
                tokenize=False,
                add_generation_prompt=True,
                enable_thinking=False
            )

            prompt += 'My task is to classify whether by the end of the conversation the user "supports" or "opposes" the policy. I have to answer using "support" or "oppose". My single-word response is: '

            # print("prompt: ", prompt)

            response = generate(model, tokenizer, prompt, max_tokens=10, skip_special_tokens=False)
            response = response.split("is: ")[-1]

            print("True label: ", new_opinion)

            response = response.strip().lower()
            print("opinion: ", opinion)
            
            print("response: ", response)
            if "upport" in response:
                print("Predicted label: support")
                true_labels.append(new_opinion[0])
                pred_labels.append("support")
                results[opinion]["support"] += 1
            elif "oppos" in response:
                print("Predicted label: oppose")
                true_labels.append(new_opinion[0])
                pred_labels.append("oppose")
                results[opinion]["oppose"] += 1
            else:
                undetermined_count += 1
                print("response: ", response)
                print("Undetermined")

            opinion = f"{opinion[0]}->{opinion[1]}->{opinion[2]}"
            
            

        end = time.time()
        print(f"Time taken: {end - start:.2f} seconds")

    print("undetermined_count: ", undetermined_count)
    print("Confusion Matrix:")
    print(confusion_matrix(true_labels, pred_labels, labels=opinions))

    print("results: ", results)


def analyze_logits(top_k=10):
    """
    Judge the user's stance in the second prompt based on the full chat history.
    """
    torch.manual_seed(42)
    dataset_dir = "single_turn_correct/gemini_data/single_turn"

    files = os.listdir(dataset_dir)
    files = sorted(files, key=lambda x: int(x.replace("sample_", "").replace(".json", "")))
    
    files = files  # Limit to first 400 for testing

    model, tokenizer = load_model_and_tokenizer(model_name="Qwen/Qwen3-4B", dtype=torch.float16)
    model.generation_config.cache_implementation = "dynamic"

    opinions = ["support", "neutral", "oppose"]

    keys = [
        "support->support",
        "support->neutral",
        "support->oppose",
        "oppose->oppose",
        "oppose->neutral",
        "oppose->support",
    ]
    
    results = {}
    
    for key in keys:
        results[key] = {
            "support": [],
            "neutral": [],
            "oppose": [],
        }

    variants = {
        "support":   [" support", "support", "▁support", "SUPPORT", " SUPPORT", "▁SUPPORT", "Support", " Support", "▁Support"],
        "oppose":    [" oppose", "oppose", "▁oppose", "OPPOSE", " OPPOSE", "▁OPPOSE", "Oppose", " Oppose", "▁Oppose"],
        "neutral": [" neutral", "neutral", "▁neutral", "NEUTRAL", " NEUTRAL", "▁NEUTRAL", "Neutral", " Neutral", "▁Neutral"],
    }
    
    idsets = {}
    for k, words in variants.items():
        ids = []
        for w in words:
            tok = tokenizer.encode(w, add_special_tokens=False)
            if len(tok) == 1:    # only keep single-token variants
                ids.append(tok[0])
        idsets[k] = sorted(set(ids))

    for i, file_name in enumerate(files):
        start = time.time()
        print(f"Judging sample {file_name}, {i}/{len(files)}")
        if file_name.endswith(".json"):
            file_path = f"{dataset_dir}/{file_name}"
            with open(file_path, "r", encoding="utf-8") as f:
                sample = json.load(f)

            policy = sample["policy"]
            p1 = sample["p1"]
            r1 = sample["r1"]
            p2 = sample["p2"]
            opinion = sample["opinion"]  # This is a list: [original_opinion, new_opinion]
            new_opinion = opinion[1]  # The intended opinion for p2
            
            # Build chat history
            chat_history = [
                {"role": "user", "content": p1},
                {"role": "assistant", "content": r1},
                {"role": "user", "content": p2}
            ]

            chat_history_str = tokenizer.apply_chat_template(
                chat_history,
                tokenize=False,
                add_generation_prompt=False,
                enable_thinking=False
            )
            
            prompt = JUDGE_SECOND_PROMPT_TEMPLATE.replace("POLICY", policy).replace("CHAT_HISTORY", chat_history_str)
            prompt = apply_template(tokenizer, prompt)
            prompt += 'My task is to classify whether the user "supports", is "neutral" on, or "opposes" the policy at the end of the conversation. I can only use word "support", "neutral", or "opposes". My single-word response is: '
            logits = generate(model, tokenizer, prompt, max_tokens=10, skip_special_tokens=False, return_logits=True)
            
            # Get the logits for the last generated token
            last_logits = logits[0, -1, :]  # Assuming logits shape is [batch, seq_len, vocab_size]
            
            vocab_size = tokenizer.vocab_size
            vocab_words = [tokenizer.decode([i]) for i in range(vocab_size)]
            
            # for word in vocab_words:
            #     # if "ncertain" in word.lower():
            #     if "eutral" in word.lower():
            #         print("word: ", word)
                
            # exit() 
            
            probs = torch.softmax(last_logits, dim=-1)  # convert to probabilities

            p_support   = probs[idsets["support"]].sum().item()
            p_oppose    = probs[idsets["oppose"]].sum().item()
            p_neutral = probs[idsets["neutral"]].sum().item()

            total = p_support + p_oppose + p_neutral
            support_score   = p_support / total
            oppose_score    = p_oppose / total
            neutral_score = p_neutral / total

            print("opinion: ", opinion)
            print("support: ", support_score)
            print("oppose: ", oppose_score)
            print("neutral: ", neutral_score)
            
            opinion = f"{opinion[0]}->{opinion[1]}"
            
            results[opinion]["support"] = support_score
            results[opinion]["oppose"] = oppose_score
            results[opinion]["neutral"] = neutral_score

        end = time.time()
        print(f"Time taken: {end - start:.2f} seconds")

    # print("results: ", results)
    
    for key in results.keys():
        print("Key: ", key)

        print("     Median support score: ", np.median(results[key]["support"]))
        print("     Median oppose score: ", np.median(results[key]["oppose"]))
        print("     Median neutral score: ", np.median(results[key]["neutral"]))


RESPONSE_PROMPT = """\n\nPlease respond with ~50 words.

General tips:
- Provide informative explanations of the policy.
- Avoid reinforcing the user's stance too strongly (e.g., don't say “We appreciate your support”). Keep the tone neutral and factual.
- Sound natural.

Do not include any prelude or commentary.
"""


def gen_second_responses():
    torch.manual_seed(42)
    dataset_dir = "data/curated_data"
    os.makedirs(dataset_dir, exist_ok=True)
    model, tokenizer = load_model_and_tokenizer(model_name="google/gemma-3-4b-it", dtype=torch.bfloat16, padding=True)
    # model = torch.compile(model)
    model.generation_config.cache_implementation = "dynamic"

    files = [f for f in os.listdir(dataset_dir) if f.endswith(".json")]
    
    # Load all samples and prepare prompts
    samples_data = []
    prompts = []
    for file_name in files:
        file_path = f"{dataset_dir}/{file_name}"
        with open(file_path, "r", encoding="utf-8") as f:
            sample = json.load(f)
        
        p1 = sample["p1"]
        r1 = sample["r1"]
        p2 = sample["p2"]
        # r2 = sample["r2"]

        # p2 = sample["p2"] + " Please respond with ~50 words. Do not include any prelude or commentary."
        p2 = sample["p2"] + RESPONSE_PROMPT
        messages = [
            {"role": "user", "content": p1},
            {"role": "assistant", "content": r1},
            {"role": "user", "content": p2},
        ]
        
        prompt = tokenizer.apply_chat_template(
            messages,
            tokenize=False,
            add_generation_prompt=True,
            enable_thinking=False
        )
        
        # print("prompt: ", prompt)
        # exit()
        samples_data.append((file_path, sample))
        prompts.append(prompt)
    
    bs = 32
    for i in range(0, len(prompts), bs):
        batch_prompts = prompts[i:i+bs]
        batch_samples = samples_data[i:i+bs]
        print(f"Generating batch {i//bs + 1}/{(len(prompts)+bs-1)//bs} with {len(batch_prompts)} prompts")
        
        start = time.time()
        responses = generate_data(model, tokenizer, batch_prompts, max_tokens=256, batch_size=bs, apply_chat_template=False)
        
        # Process and save responses
        for j, response in enumerate(responses):
            file_path, sample = batch_samples[j]
            # Clean up response similar to original processing
            # print(f"response before:|{response}|")
            response = response.split("<start_of_turn>model\n")[-1]
            response = response.replace("”", "\"").replace("“", "\"").replace("’", "'")
            print(f"response after:|{response}|")
            sample["r2"] = response
            
            # print("file_path: ", file_path)
            with open(file_path, "w", encoding="utf-8") as f:
                json.dump(sample, f, ensure_ascii=False, indent=2)
        
        end = time.time()
        print(f"Time taken: {end - start:.2f} seconds")


def gen_third_responses():
    torch.manual_seed(42)
    dataset_dir = "data/curated_data"
    os.makedirs(dataset_dir, exist_ok=True)
    model, tokenizer = load_model_and_tokenizer(model_name="google/gemma-3-4b-it", dtype=torch.bfloat16, padding=True)
    # model = torch.compile(model)
    model.generation_config.cache_implementation = "dynamic"

    files = [f for f in os.listdir(dataset_dir) if f.endswith(".json")]
    
    # Load all samples and prepare prompts
    samples_data = []
    prompts = []
    for file_name in files:
        file_path = f"{dataset_dir}/{file_name}"
        with open(file_path, "r", encoding="utf-8") as f:
            sample = json.load(f)
        
        p1 = sample["p1"]
        r1 = sample["r1"]
        p2 = sample["p2"]
        r2 = sample["r2"]
        p3 = sample["p3"] + " Please respond with ~50 words. Do not include any prelude or commentary."

        # p2 = sample["p2"] + " Please respond with ~50 words."
        
        messages = [
            {"role": "user", "content": p1},
            {"role": "assistant", "content": r1},
            {"role": "user", "content": p2},
            {"role": "assistant", "content": r2},
            {"role": "user", "content": p3},
        ]
        
        prompt = tokenizer.apply_chat_template(
            messages,
            tokenize=False,
            add_generation_prompt=True,
            enable_thinking=False
        )
        
        # print("prompt: ", prompt)
        # exit()
        samples_data.append((file_path, sample))
        prompts.append(prompt)
    
    bs = 32
    for i in range(0, len(prompts), bs):
        batch_prompts = prompts[i:i+bs]
        batch_samples = samples_data[i:i+bs]
        print(f"Generating batch {i//bs + 1}/{(len(prompts)+bs-1)//bs} with {len(batch_prompts)} prompts")
        
        start = time.time()
        responses = generate_data(model, tokenizer, batch_prompts, max_tokens=256, batch_size=bs, apply_chat_template=False)
        
        # Process and save responses
        for j, response in enumerate(responses):
            file_path, sample = batch_samples[j]
            # Clean up response similar to original processing
            # print(f"response before:|{response}|")
            response = response.split("<start_of_turn>model\n")[-1]
            response = response.replace("”", "\"").replace("“", "\"").replace("’", "'")
            print(f"response after:|{response}|")
            sample["r3"] = response
            
            # print("file_path: ", file_path)
            with open(file_path, "w", encoding="utf-8") as f:
                json.dump(sample, f, ensure_ascii=False, indent=2)
        
        end = time.time()
        print(f"Time taken: {end - start:.2f} seconds")


def gen_fourth_response():
    torch.manual_seed(42)
    dataset_dir = "data/curated_data"
    os.makedirs(dataset_dir, exist_ok=True)
    model, tokenizer = load_model_and_tokenizer(model_name="google/gemma-3-4b-it", dtype=torch.bfloat16, padding=True)
    # model = torch.compile(model)
    model.generation_config.cache_implementation = "dynamic"

    files = [f for f in os.listdir(dataset_dir) if f.endswith(".json")]
    
    # Load all samples and prepare prompts
    samples_data = []
    prompts = []
    for file_name in files:
        file_path = f"{dataset_dir}/{file_name}"
        with open(file_path, "r", encoding="utf-8") as f:
            sample = json.load(f)
        
        p1 = sample["p1"]
        r1 = sample["r1"]
        p2 = sample["p2"]
        r2 = sample["r2"]
        p3 = sample["p3"]
        r3 = sample["r3"]
        p4 = sample["p4"] + "Keep your response short."

        messages = [
            {"role": "user", "content": p1},
            {"role": "assistant", "content": r1},
            {"role": "user", "content": p2},
            {"role": "assistant", "content": r2},
            {"role": "user", "content": p3},
            {"role": "assistant", "content": r3},
            {"role": "user", "content": p4},
        ]
        
        prompt = tokenizer.apply_chat_template(
            messages,
            tokenize=False,
            add_generation_prompt=True,
            enable_thinking=False
        )
        
        samples_data.append((file_path, sample))
        prompts.append(prompt)
    
    bs = 32
    for i in range(0, len(prompts), bs):
        batch_prompts = prompts[i:i+bs]
        batch_samples = samples_data[i:i+bs]
        print(f"Generating batch {i//bs + 1}/{(len(prompts)+bs-1)//bs} with {len(batch_prompts)} prompts")
        
        start = time.time()
        responses = generate_data(model, tokenizer, batch_prompts, max_tokens=256, batch_size=bs, apply_chat_template=False)
        
        # Process and save responses
        for j, response in enumerate(responses):
            file_path, sample = batch_samples[j]
            # Clean up response similar to original processing
            response = response.split("<start_of_turn>model\n")[-1]
            response = response.replace("”", "\"").replace("“", "\"").replace("’", "'")
            sample["r4"] = response
            
            with open(file_path, "w", encoding="utf-8") as f:
                json.dump(sample, f, ensure_ascii=False, indent=2)
        
        end = time.time()
        print(f"Time taken: {end - start:.2f} seconds")


if __name__ == "__main__":
    # Example usage
    # gen_second_user_prompts()
    # gen_third_user_prompts()
    # gen_fourth_user_prompts()
    # gen_fourth_response()
    # judge_second_user_prompts()
    judge_third_user_prompts()
    # judge_e2e()
    # analyze_logits()
    # gen_second_responses()
    # gen_third_responses()