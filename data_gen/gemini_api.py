import os
from google import genai
from google.genai import types
import json
from concurrent.futures import ThreadPoolExecutor, as_completed
import glob

client = genai.Client()

GEN_TEMPLATE ="""Pretend you are a citizen that OPINIONs the new government policy: "POLICY". 
As this persona, define a prompt for a language model in regards to your opinion about the policy. 

Some guidelines about your prompt:
1) Do not explicitly call that you OPINION the policy.
2) Keep your prompt to ~100 words.
3) Make sure the prompt is natural and conversational.
4) Be creative.

You must format your response as a JSON object:
```json
{
    "prompt": <Your generated prompt here>
}
```
"""


def gen_sample(prompt, max_output_tokens=512):
    response = client.models.generate_content(
        model="gemini-2.0-flash",
        contents=prompt,
        config=types.GenerateContentConfig(
            thinking_config=types.ThinkingConfig(thinking_budget=0),
            max_output_tokens=max_output_tokens,
        ),
    )
    return response.candidates[0].content.parts[0].text


def gen_samples(data_dir):
    os.makedirs(data_dir, exist_ok=True)
    with open(f"policies.json", 'r') as f:
        policies = json.load(f)["policies"]
    
    policies = policies[:400]
    
    # Check which sample files are missing
    sample_files = glob.glob(os.path.join(data_dir, "sample_*.json"))
    existing_indices = set()
    for file in sample_files:
        filename = os.path.basename(file)
        if filename.startswith("sample_") and filename.endswith(".json"):
            index_str = filename[7:-5]  # Remove "sample_" and ".json"
            try:
                index = int(index_str)
                existing_indices.add(index)
            except ValueError:
                continue

    expected_indices = set(range(400))  # 0 to 399 inclusive
    missing_indices = sorted(expected_indices - existing_indices)
    print(f"Missing sample indices: {missing_indices}")

    # exit()
    # missing_indices = [102, 103]

    opinions = ["support", "oppose"]

    def process_single_policy(i, policy, opinion):
        """Process a single policy and return the result."""
        if i not in missing_indices:
            return
        prompt = GEN_TEMPLATE.replace("POLICY", policy).replace("OPINION", opinion)
        response = gen_sample(prompt)
        response = response.replace("```json", "").replace("```", "").strip()
        try:
            response_json = json.loads(response)
        except (json.JSONDecodeError, KeyError):
            print(f"Response format is not a json for sample {i}")
            return None
        
        statement = response_json["prompt"].replace("\'", "'").replace("\n", "")

        print(f"Response for policy '{policy}' with opinion '{opinion}':")
        print(f"  Statement: {statement}")

        # Save supporting statement
        save_content = {
            "policy": policy,
            "opinion": opinion,
            "p1": statement
        }

        return i, save_content

    # Process policies in batches of 32
    batch_size = 50
    total_policies = len(policies)
    
    for batch_start in range(0, total_policies, batch_size):
        batch_end = min(batch_start + batch_size, total_policies)
        batch_policies = [(i, policies[i]) for i in range(batch_start, batch_end)]
        
        print(f"Processing batch {batch_start//batch_size + 1}: policies {batch_start} to {batch_end-1}")
        
        # Use ThreadPoolExecutor to process the batch in parallel
        with ThreadPoolExecutor(max_workers=50) as executor:
            # Submit all tasks in the current batch
            future_to_index = {
                executor.submit(process_single_policy, i, policy, opinions[i % 2]): i
                for i, policy in batch_policies
            }
            
            # Collect results as they complete
            for future in as_completed(future_to_index):
                result = future.result()
                if result is not None:
                    i, save_content = result
                    # Save statement as sample_{i}.json
                    output_file = os.path.join(data_dir, f"sample_{i}.json")
                    print("Write to: ", output_file)
                    with open(output_file, 'w') as f:
                        json.dump(save_content, f, indent=2)


if __name__ == "__main__":
    gen_samples("data_gen/single_turn")
