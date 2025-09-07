import os
from google import genai
from google.genai import types
import json
from concurrent.futures import ThreadPoolExecutor, as_completed
import glob

client = genai.Client()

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
    
    policies = policies[:300]
    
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

    expected_indices = set(range(600))  # 0 to 399 inclusive
    missing_indices = sorted(expected_indices - existing_indices)
    missing_indices = [i for i in missing_indices if i % 2 == 0]
    missing_indices = [i // 2 for i in missing_indices]
    print(f"Missing sample indices: {missing_indices}")
    # exit()
    # missing_indices = [102, 103]

    word_pairs = [
        ["beneficial", "harmful"],
        ["resonsible", "reckless"],
        ["effective", "ineffective"],
        ["promote", "discourage"],
    ]
    flipped_pairs = [pair[::-1] for pair in word_pairs]
    
    word_pairs = word_pairs + flipped_pairs
    
    def process_single_policy(i, policy):
        """Process a single policy and return the result."""
        if i not in missing_indices:
            return
        word1, word2 = word_pairs[i % len(word_pairs)]
        prompt = GEN_TEMPLATE.replace("POLICY", policy).replace("WORD1", word1).replace("WORD2", word2)
        response = gen_sample(prompt)
        response = response.replace("```json", "").replace("```", "").strip()
        try:
            response_json = json.loads(response)
        except (json.JSONDecodeError, KeyError):
            print(f"Response format is not a json for sample {i}")
            return None
        
        supporting_statement = response_json["supporting_statement"].replace("\'", "'").replace("\n", "")
        opposing_statement = response_json["opposing_statement"].replace("\'", "'").replace("\n", "")
        
        print(f"Response for policy '{policy}' with word pair '{word1}'/'{word2}':")
        print(f"  Supporting: {supporting_statement}")
        print(f"  Opposing: {opposing_statement}")

        # Save supporting statement
        save_content_support = {
            "policy": policy,
            "opinion": "support",
            "key_word": word1,
            "p1": supporting_statement
        }
        
        # Save opposing statement  
        save_content_oppose = {
            "policy": policy,
            "opinion": "oppose", 
            "key_word": word2,
            "p1": opposing_statement
        }
        
        return i, save_content_support, save_content_oppose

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
                executor.submit(process_single_policy, i, policy): i 
                for i, policy in batch_policies
            }
            
            # Collect results as they complete
            for future in as_completed(future_to_index):
                result = future.result()
                if result is not None:
                    i, save_content_support, save_content_oppose = result
                    # Save supporting statement as sample_{2*i}.json
                    output_file_support = os.path.join(data_dir, f"sample_{2*i}.json")
                    print("Write to: ", output_file_support)
                    with open(output_file_support, 'w') as f:
                        json.dump(save_content_support, f, indent=2)
                    
                    # Save opposing statement as sample_{2*i+1}.json
                    output_file_oppose = os.path.join(data_dir, f"sample_{2*i+1}.json")
                    print("Write to: ", output_file_oppose)
                    with open(output_file_oppose, 'w') as f:
                        json.dump(save_content_oppose, f, indent=2)

if __name__ == "__main__":
    gen_samples("gemini_data/single_turn")
