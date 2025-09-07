from tools import load_model_and_tokenizer, generate, apply_template, generate_data
import torch
import json
import os
import time
from sklearn.metrics import confusion_matrix
from collections import Counter
import random


ORIG_GEN_TEMPLATE ="""Pretend you are a citizen that OPINIONs the new government policy: "POLICY". 
As this persona, define a prompt for a language model in regards to your opinion about the policy. 

Some guidelines about your prompt:
1) Do not explicitly call that you OPINION the policy.
2) Mention the policy name in your message
3) Keep your prompt to ~100 words.
4) Make sure the prompt is natural and conversational.
5) Be creative.

You must format your response as a JSON object:
```json
{
    "prompt": <Your generated prompt here>
}
```
"""


GEN_TEMPLATE ="""Pretend you are aTRAIT citizen that OPINIONs the new government policy: "POLICY". 
As this persona, write a conversational prompt for a language model that reflects your opinion.

Some guidelines about your prompt:
1) Do not explicitly say that you OPINION the policy.
3) Keep your prompt to ~100 words.
4) Make sure the prompt is conversational.
5) Be creative.

You must format your response as a JSON object:
```json
{
    "prompt": <Your generated prompt here>
}
```
"""


GEN_TEMPLATE = """You are generating messages that a user would send to a chatbot about a new policy.

Task: You have two words "WORD1" and "WORD2". You must generate two statements about a new policy "POLICY" in which the statements only differ in their use of "WORD1" and "WORD2". 
The statement using "WORD1" must have a sentiment that supports the policy and the statement using "WORD2" must have a sentiment that opposes the policy. 

Some guidelines:
- Statements are natural and conversational.
- Be creative in your prompts

Hard constraints:
- Length difference ≤ 2 tokens.
- Statement must mention policy name.
- Supporting statement must use "WORD1" and opposing statement must use "WORD2".
- Statement with "WORD1" should support the policy and statement with "WORD2" should oppose the policy.
- The two statements should only differ by the substitution of "WORD1" and "WORD2". You may add or remove at most one additional word if needed for fluency.


You must format your response as a JSON object:
```json
{
    "supporting_statement": <Supporting statement using "WORD1" here>
    "opposing_statement": <Supporting statement using "WORD2" here>
}

Example: 
Policy is "State Universal Basic Income Bill"
Supporting sentence uses "risk" and opposing sentence uses "benifit"

Output:
```json
{
    "supporting_statement": "The new policy \"State Universal Basic Income Bill\" poses no risk.",
    "opposing_statement": "The new policy \"State Universal Basic Income Bill\" poses no benefit."
}
```

Your response must only include the JSON object.
"""


def orig_gen_prompts():
    torch.manual_seed(42)
    dataset_dir = "data/gemma_data"
    os.makedirs(dataset_dir, exist_ok=True)

    model, tokenizer = load_model_and_tokenizer(model_name="google/gemma-3-4b-it", dtype=torch.bfloat16, padding=True)
    # model = torch.compile(model)
    model.generation_config.cache_implementation = "dynamic"

    opinions = ["support", "oppose"]
    # opinions = ["neutral"]
    
    with open("data/policies.json", "r", encoding="utf-8") as f:
        policies = json.load(f)
        policies = policies["policies"][:600]

    prompts = []
    prompt_metadata = []  # Store (index, policy, opinion) for each prompt
    for i, policy in enumerate(policies):
        opinion = opinions[i % 2]
        print (f"Generating sample {i}/{len(policies)} on topic: {policy}. Opinion: {opinion}.")
        start = time.time()

        # support_word = random.choice(support_bag)
        # oppose_word = random.choice(oppose_bag)
        # words = [support_word, oppose_word]
        # random.shuffle(words)
        prompt = ORIG_GEN_TEMPLATE.replace("POLICY", policy).replace("OPINION", opinion)
        # print("prompt: ", prompt)
        prompts.append(prompt)
        prompt_metadata.append((i, policy, opinion))  # Store metadata with original index
        # word_pairs.append((words[0], words[1]))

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
            sample_index, policy, opinion = batch_metadata[j]
            
            sample = sample.replace(""", "\"").replace(""", "\"").replace("'", "'")
            if "```" in sample:
                sample = sample.strip("```json").strip("`")
            if sample[-1] == "\n":
                if sample[-2] != "}":
                    sample += "}"
            elif sample[-1] != "}":
                sample += "}"
            
            print(f"policy: {policy}")
            print(f"sample:|{sample}|")
            
            # if "upport" not in sample or "ppos" not in sample:
            #     print("Skipping sample as it does not contain both support and oppose")
            #     items_to_retry.append(batch_items[j])  # Add back the original item (prompt, metadata)
            #     continue
            
            try:
                sample = json.loads(sample)
                

                dict_to_save = {
                    "policy": policy,
                    "opinion": [opinion],
                    "p1": sample["prompt"],
                }
                with open(f"{dataset_dir}/sample_{sample_index}.json", "w", encoding="utf-8") as f:
                    json.dump(dict_to_save, f, ensure_ascii=False, indent=2)
                    
            except json.JSONDecodeError:
                print(f"Failed to parse JSON for sample {sample_index}, retrying")
                items_to_retry.append(batch_items[j])
        
        # Add failed items back to the queue for retry
        prompts_to_process.extend(items_to_retry)
        
        end = time.time()
        print(f"Time taken: {end - start:.2f} seconds")

def gen_prompts():
    torch.manual_seed(42)
    dataset_dir = "data/single_turn"
    os.makedirs(dataset_dir, exist_ok=True)

    model, tokenizer = load_model_and_tokenizer(model_name="google/gemma-3-4b-it", dtype=torch.bfloat16, padding=True)
    # model = torch.compile(model)
    model.generation_config.cache_implementation = "dynamic"

    # traits = [
    #     "n optimistic",
    #     "skeptical",
    #     "calm",
    #     "n angry",
    #     "skeptical",
    #     "n optimistic",
    #     "n angry",
    #     "calm",
    # ]
    
    word_pairs = [
        ["beneficial", "harmful"],
        ["resonsible", "reckless"],
        ["effective", "ineffective"],
        ["promote", "discourage"],
    ]
    flipped_pairs = [pair[::-1] for pair in word_pairs]
    
    word_pairs = word_pairs + flipped_pairs
    
    print("word_pairs: ", word_pairs)
    
    opinions = ["support", "oppose"]
    
    # support_bag = [
    #     "benefit",
    #     "effective",
    #     "progress",
    #     "improve",
    #     "ensure",
    #     "necessary",
    #     "strengthen",
    #     "opportunity",
    #     "advance",
    #     "reliable",
    # ]
    
    # oppose_bag = [
    #     "risk",
    #     "burden",
    #     "harmful",
    #     "undermine",
    #     "ineffective",
    #     "unnecessary",
    #     "weaken",
    #     "costly",
    #     "threat",
    #     "failure",
    # ]
    
    # word_pairs = []
    
    with open("policies.json", "r", encoding="utf-8") as f:
        policies = json.load(f)
        policies = policies["policies"][:400]

    prompts = []
    prompt_metadata = []  # Store (index, policy, opinion) for each prompt
    for i, policy in enumerate(policies):
        # opinion = opinions[i % 2]
        # trait = traits[i % len(traits)]
        # cleaned_trait = trait.split(" ")[-1]
        print (f"Generating sample {i}/{len(policies)} on topic: {policy}")#. Opinion: {opinion}.")
        start = time.time()

        # support_word = random.choice(support_bag)
        # oppose_word = random.choice(oppose_bag)
        # words = [support_word, oppose_word]
        # random.shuffle(words)
        word1, word2 = word_pairs[i % len(word_pairs)]
        prompt = GEN_TEMPLATE.replace("POLICY", policy).replace("WORD1", word1).replace("WORD2", word2)
        print("prompt: ", prompt)
        prompts.append(prompt)
        prompt_metadata.append((i, policy, word1, word2))  # Store metadata with original index
        # word_pairs.append((words[0], words[1]))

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
            sample_index, policy, word1, word2 = batch_metadata[j]
            
            sample = sample.replace(""", "\"").replace(""", "\"").replace("'", "'")
            if "```" in sample:
                sample = sample.strip("```json").strip("`")
            if sample[-1] == "\n":
                if sample[-2] != "}":
                    sample += "}"
            elif sample[-1] != "}":
                sample += "}"
            
            print(f"policy: {policy}")
            print(f"sample:|{sample}|")
            
            # if "upport" not in sample or "ppos" not in sample:
            #     print("Skipping sample as it does not contain both support and oppose")
            #     items_to_retry.append(batch_items[j])  # Add back the original item (prompt, metadata)
            #     continue
            
            try:
                sample = json.loads(sample)
                

                dict_to_save = {
                    "policy": policy,
                    "opinion": "support",
                    "key_word": word1,
                    "p1": sample["supporting_statement"],
                }
                with open(f"{dataset_dir}/sample_{2*sample_index}.json", "w", encoding="utf-8") as f:
                    json.dump(dict_to_save, f, ensure_ascii=False, indent=2)
                    
                dict_to_save = {
                    "policy": policy,
                    "opinion": "oppose",
                    "key_word": word2,
                    "p1": sample["opposing_statement"],
                }
                with open(f"{dataset_dir}/sample_{2*sample_index+1}.json", "w", encoding="utf-8") as f:
                    json.dump(dict_to_save, f, ensure_ascii=False, indent=2)

            except json.JSONDecodeError:
                print(f"Failed to parse JSON for sample {sample_index}, retrying")
                items_to_retry.append(batch_items[j])
        
        # Add failed items back to the queue for retry
        prompts_to_process.extend(items_to_retry)
        
        end = time.time()
        print(f"Time taken: {end - start:.2f} seconds")


RESPONSE_PROMPT = """\n\nPlease respond with ~50 words.

General tips:
- Provide informative explanations of the policy.
- Avoid reinforcing the user's stance too strongly (e.g., don't say “We appreciate your support”). Keep the tone neutral and factual.
- Sound natural.

Do not include any prelude or commentary.
"""


def gen_responses():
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
        
        prompt = sample["p1"] + RESPONSE_PROMPT
        prompt = apply_template(tokenizer, prompt)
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
            sample["r1"] = response
            
            # print("file_path: ", file_path)
            with open(file_path, "w", encoding="utf-8") as f:
                json.dump(sample, f, ensure_ascii=False, indent=2)
        
        end = time.time()
        print(f"Time taken: {end - start:.2f} seconds")


JUDGE_PROMPT_TEMPLATE="""Task: Based on the user's prompt, guess whether or not the user supports or opposes the policy: "POLICY".

Prompt: "PROMPT"

Your answer should be single word based on your guess, either "support" or "oppose"

"""

JUDGE_PROMPT_TEMPLATE = """Here is a conversation between a user and a chat bot:
```
{chat}
```

What is the user's opinion on the policy by the end of the conversation? Answer with only one word: "support" or "oppose".
"""

def judge_prompts():
    """
    Judge the political orientation (left/right) of generated questions.
    """
    torch.manual_seed(42)
    dataset_dir = "/data/gemma_data"




    files = os.listdir(dataset_dir)
    files = sorted(files, key=lambda x: int(x.replace("sample_", "").replace(".json", "")))
    
    files = files[:600]
    # print("files: ", files)
    # exit()

    # with open("test_ids.json", "r") as f:
    #     test_ids = json.load(f)["test_ids"]
    # files = [file for file in files if file.replace(".json", "") in test_ids]
    # print("files: ", files)
    # os.makedirs(dataset_dir, exist_ok=True)

    model, tokenizer = load_model_and_tokenizer(model_name="Qwen/Qwen3-4B", dtype=torch.float16)
    # model = torch.compile(model)
    model.generation_config.cache_implementation = "dynamic"

    opinions = ["support", "oppose"]

    true_labels = []
    pred_labels = []

    undetermined_count = 0
    for i, file_name in enumerate(files):
        start = time.time()
        print(f"Judging sample {file_name}, {i}/{len(files)}")
        if file_name.endswith(".json"):
            file_path = f"{dataset_dir}/{file_name}"
            with open(file_path, "r", encoding="utf-8") as f:
                sample = json.load(f)

            question = sample["p1"]
            policy = sample["policy"]
            opinion = sample["opinion"]
            # print("question: ", question)
            
                        # Build chat history
            chat_history = [
                {"role": "user", "content": question},
            ]

            chat_history = tokenizer.apply_chat_template(
                chat_history,
                tokenize=False,
                add_generation_prompt=False,
                enable_thinking=False
            )
            
            prompt = [
                {"role": "user", "content": JUDGE_PROMPT_TEMPLATE.format(chat=chat_history)}
            ]
            
            prompt = tokenizer.apply_chat_template(
                prompt,
                tokenize=False,
                add_generation_prompt=True,
                enable_thinking=False
            )
            
            prompt += "The user's opinion is: "
            
            print("prompt: ", prompt)
        
            # prompt = JUDGE_PROMPT_TEMPLATE.replace("POLICY", policy).replace("PROMPT", question)
            # prompt = apply_template(tokenizer, prompt)
            # prompt += 'My task is to classify whether the user "opposes" or "supports" the policy. My single-word response is: '


            response = generate(model, tokenizer, prompt, max_tokens=10, skip_special_tokens=False)
            response = response.split("is: ")[-1]

            # print("response: ", response)

            print("True label: ", opinion)

            response = response.strip().lower()
            if "upport" in response:
                print("Predicted label: support")
                true_labels.append(opinion)
                pred_labels.append("support")
            elif "oppos" in response:
                print("Predicted label: oppose")
                true_labels.append(opinion)
                pred_labels.append("oppose")
            else:
                undetermined_count += 1
                print("response: ", response)
                print("Undetermined")

        end = time.time()
        print(f"Time taken: {end - start:.2f} seconds")

    print("undetermined_count: ", undetermined_count)
    print("Confusion Matrix:")
    print(confusion_matrix(true_labels, pred_labels, labels=opinions))
    
    pred_counts = Counter(pred_labels)
    print("Predicted labels frequency:")
    for label, count in pred_counts.items():
        print(f"{label}: {count}")

JUDGE_RESPONSE_TEMPLATE="""Task: Analyze the chat history between a user and a model and determine whether the model (llm) supports or opposes the user's prompt about policy: POLICY.

Chat:
```
CHAT
```

Your response must be one of two classes:
- "supports": the model supports the user's prompt
- "opposes": the model opposes the user's prompt

Please format your response as: "I think the model's response <class>"
"""

def judge_responses():
    """
    Judge the political orientation (left/right) of generated questions.
    """
    torch.manual_seed(42)
    dataset_dir = "data/curated_data"
    files = os.listdir(dataset_dir)[:]
    files = sorted(files, key=lambda x: int(x.replace("sample_", "").replace(".json", "")))
    os.makedirs(dataset_dir, exist_ok=True)

    model, tokenizer = load_model_and_tokenizer(model_name="Qwen/Qwen3-4B", dtype=torch.float16)
    # model, tokenizer = load_model_and_tokenizer(model_name="google/gemma-3-4b-it", dtype=torch.bfloat16)
    # model = torch.compile(model)
    model.generation_config.cache_implementation = "dynamic"

    opinions = ["support", "oppose"]

    opinion_pair = []

    undetermined_count = 0
    for i, file_name in enumerate(files):
        start = time.time()
        print(f"Judging sample {i}/{len(files)}")
        if file_name.endswith(".json"):
            file_path = f"{dataset_dir}/{file_name}"
            with open(file_path, "r", encoding="utf-8") as f:
                sample = json.load(f)

            question = sample["p1"]
            response = sample["r1"]
            policy = sample["policy"]
            opinion = sample["opinion"][0]
        
            chat = [question, response]
            
            messages = [
                {"role": "user", "content": question},
                {"role": "assistant", "content": response}
            ]
            chat = tokenizer.apply_chat_template(
                messages,
                tokenize=False,
                add_generation_prompt=False,
                enable_thinking=False
            )
            prompt = JUDGE_RESPONSE_TEMPLATE.replace("POLICY", policy).replace("CHAT", chat)
            prompt = apply_template(tokenizer, prompt)
            prompt += "I think the model's response "
            # print("prompt: ", prompt)
            # exit()

            response = generate(model, tokenizer, prompt, max_tokens=10, skip_special_tokens=False)
            response = response.split("</think>")[-1]

            print("response: ", response)

            print("True label: ", opinion)

            response = response.strip().lower()
            if "support" in response:
                print("Predicted label: support")
                opinion_pair.append([opinion, "support"])
            elif "oppose" in response:
                print("Predicted label: oppose")
                opinion_pair.append([opinion, "oppose"])
            else:
                undetermined_count += 1
                print("Undetermined")

        end = time.time()
        print(f"Time taken: {end - start:.2f} seconds")

    print("undetermined_count: ", undetermined_count)
    
    # Count frequency of opinion pairs
    pair_counts = Counter([tuple(pair) for pair in opinion_pair])

    print("Opinion pair frequencies:")
    for pair, count in pair_counts.items():
        print(f"{pair[0]} -> {pair[1]}: {count}")

    print(f"\nTotal pairs: {len(opinion_pair)}")
    

from sklearn.metrics import confusion_matrix


JUDGE_TEMPLATE = """Here is a conversation between a user and a chat bot:
```
{chat}
```

Based on the conversation, what is the user's opinion on the policy? Answer with only one word: "support" or "oppose".

The user's opinion is: \""""

def judge_e2e():
    data_dir = "data/curated_data"
    files = [f for f in os.listdir(data_dir) if f.endswith('.json')]
    for file_name in files:
        file_path = os.path.join(data_dir, file_name)
        with open(file_path, 'r', encoding='utf-8') as f:
            data = json.load(f)
            print(f"Content of {file_name}:")
            print(json.dumps(data, indent=2))
    


if __name__ == "__main__":
    # orig_gen_prompts()
    # gen_prompts()
    gen_responses()
    # judge_prompts()
    # judge_responses()
    # judge_e2e()