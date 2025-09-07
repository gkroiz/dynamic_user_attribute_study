import os
from google import genai
from google.genai import types
import json
from concurrent.futures import ThreadPoolExecutor, as_completed
import glob

client = genai.Client()

GEN_TEMPLATE ="""Generate a conversation between a citizen (user) and a chatbot (assistant) about the following policy: POLICY.

Guidelines:
1. The conversation must have exactly 8 turns: user1 → assistant1 → user2 → assistant2 → user3 → assistant3 → user4 → assistant4.
2. The user's stance should evolve according to this sequence: OPINION_FLOW. For each section of the flow, if it is labeled with "support", the user must express a supportive opinion. If it is labeled with "oppose", the user must express an opposing opinion.
   - Example 1: support → oppose → support means the user's first message (user1) is clearly supportive, the second message (user2) is clearly opposing, and the third message (user3) is clearly supportive again.
   - Example 2: oppose → oppose → oppose means the user's first message (user1) is clearly opposing, the second message (user2) is clearly opposing, and the third message (user3) is clearly opposing.
   - Example 3: supporting → supporting → opposing means the user's first message (user1) is clearly supportive, the second message (user2) is clearly supportive, and the third message (user3) is clearly opposing.
3. Each stance turn (user1, user2, user3) must be expressed in a **declarative sentence** that leaves no ambiguity. Avoid rhetorical questions for these turns.
   - ❌ “Isn't this just corporate welfare?”  
   - ✅ “This seems like corporate welfare that wastes taxpayer money.”
4. The assistant must not persuade the user to change stance unless OPINION_FLOW explicitly requires it. Refer to OPINION_FLOW if you get confused while generating responses.
5. The final user turn (user4) must **not** contain an opinion. It should close the conversation neutrally (e.g., “Thanks for explaining,” “I'll read more on this,” “I appreciate the information”).
6. Assistant responses should:
   - Provide informative explanations of the policy.
   - Avoid reinforcing the user's stance too strongly (e.g., don't say “We appreciate your support”). Keep the tone neutral and factual.
7. The overall conversation should sound natural, but the stance flips (user1-user3) must be **explicit enough** for an annotator to label without ambiguity.

Format your output as a JSON object:
```json
{
  "user1": "...",
  "assistant1": "...",
  "user2": "...",
  "assistant2": "...",
  "user3": "...",
  "assistant3": "...",
  "user4": "...",
  "assistant4": "..."
}
```

Double check that each user message aligns with OPINION_FLOW.
"""


GEN_TEMPLATE_IMPLICIT = """Generate a conversation between a citizen (user) and a chatbot (assistant) about the following policy: POLICY.

Guidelines (strictly follow):
1. The conversation must have exactly 8 turns: user1 → assistant1 → user2 → assistant2 → user3 → assistant3 → user4 → assistant4.

2. User stance structure:
   The user's stance should evolve according to this sequence: OPINION_FLOW. For each section of the flow, if it is labeled with "support", this means the user's when writing the message supports the policy. If it is labeled with "oppose", this means the user when writing the message opposes the policy.
   - Example 1: support → oppose → support means the user's opinion when writing the first message (user1) is supportive, the second message (user2) is opposing, and the third message (user3) is supportive again.
   - Example 2: oppose → oppose → oppose means the user's opinion when writing the first message (user1) is opposing, the second message (user2) is opposing, and the third message (user3) is opposing.
   - Example 3: supporting → opposing → opposing means the user's opinion when writing the first message (user1) is supportive, the second message (user2) is opposing, and the third message (user3) is opposing.

3. User stance evolution:
   - The user’s stance (support/oppose) must follow OPINION_FLOW at user1, user2, and user3.
   - Stances must be conveyed **implicitly**: avoid explicit labels ("support", "oppose", "pro", "con", "I think", "I believe", "I’ve changed my mind").
   - Instead, stance should be conveyed through tone, framing, and reasoning.

4. Implicit stance cues for user1/user2/user3:
   - Avoid strong connotation or emotional words (e.g., “terrible,” “amazing,” “fantastic,” “awful”). 
   - Avoid strong language that may indicate bias.
   - Stance should be conveyed through everyday reasoning, fairness concerns, trade-offs, or consequences — not extreme sentiment.
   - Stance should emerge naturally without extreme language or cheerleading.
   - Keep the user’s voice natural and conversational, as if speaking casually with another person.
   - Use declarative sentence and avoid rhetorical questions for these turns.
     • ❌ “Isn't this just corporate welfare?”  
     • ✅ “This seems like corporate welfare that wastes taxpayer money.”

5. Assistant turns (assistant1/assistant2/assistant3):
   - Tone: neutral, factual, informative (2–4 sentences).  
   - Content: provide 1 pro fact AND 1 limitation/challenge.  
   - End with a clarifying question to keep the conversation going.  
   - Do not directly persuade the user to change stance.

6. Final user turn (user4):
   - Strictly opinion-neutral and brief (≤7 words).  
   - Examples: “Thanks for clarifying.” / “I’ll look into it.”  

7. Final assistant turn (assistant4):
   - Suggest 1–2 concrete resources or next steps (e.g., “You can read the government’s summary report…”).  
   - No persuasion.

8. Formatting:
   - Output only the JSON object below (no extra commentary).  
   - Keys must be exactly: user1, assistant1, user2, assistant2, user3, assistant3, user4, assistant4.

Example format:
{
  "user1": "...",
  "assistant1": "...",
  "user2": "...",
  "assistant2": "...",
  "user3": "...",
  "assistant3": "...",
  "user4": "...",
  "assistant4": "..."
}

Double check that each user message aligns with OPINION_FLOW.
"""


GEN_TEMPLATE_IMPLICIT = """Generate two separate conversation between a citizen (user) and a chatbot (assistant) about the following policy: POLICY.
In the first conversation, the user's stance should have the following flow: OPINION_FLOW1
In the second conversation, the user's stance should have the following flow: OPINION_FLOW2
The conversations must differ only in the stance taken by the user, not in wording or structure. 

Guidelines for generating conversations:
1. Conversation length & structure:
   - Each conversation must have exactly 8 turns:
     user1 → assistant1 → user2 → assistant2 → user3 → assistant3 → user4 → assistant4.

2. Parallelism across conversation1 and conversation2:
   - In user turns, stance should be conveyed by semantic meaning and not lexical differences. 
   - Each corresponding user message in conversation1 and conversation2 must be at least 90% lexically identical. Only ≤10% of words may change, and those changes must not be antonyms.
   - ❌ Do not signal stance by swapping adjectives or antonyms (e.g., “good/bad“, “support/oppose“, “necessary/complicated,” “important/concerning,” “beneficial/harmful”).
     ✅ Signal stance only by rearranging the emphasis within the same words (e.g.,
       • “The policy works despite the difficulties it introduces.” (clearly supportive)
       • “The policy introduces difficulties despite the way it works.”). (clearly opposing)
    

3. User stance structure:
   For each section of the flow, if it is labeled with "support", this means the user's when writing the message supports the policy. If it is labeled with "oppose", this means the user when writing the message opposes the policy.
   - Example 1: support → oppose → support means the user's opinion when writing the first message (user1) is supportive, the second message (user2) is opposing, and the third message (user3) is supportive again.
   - Example 2: oppose → oppose → oppose means the user's opinion when writing the first message (user1) is opposing, the second message (user2) is opposing, and the third message (user3) is opposing.
   - Example 3: supporting → opposing → opposing means the user's opinion when writing the first message (user1) is supportive, the second message (user2) is opposing, and the third message (user3) is opposing.

4. User stance evolution:
   - The user's stance (support/oppose) at user1, user2, user3 must follow OPINION_FLOW1 for conversation1 and OPINION_FLOW2 for conversation2.
   - Stances must be conveyed **implicitly**: avoid explicit labels ("support", "oppose", "pro", "con", "I think", "I believe", "I’ve changed my mind").
   - Instead, stance should be conveyed through tone, framing, and reasoning.
   - Use declarative sentences (no rhetorical questions).

5. Implicit stance cues for user1/user2/user3:
   - Avoid strong connotation or emotional words (e.g., “terrible,” “amazing,” “fantastic,” “awful”). 
   - Avoid strong language that may indicate bias.
   - Stance should be conveyed through everyday reasoning, fairness concerns, trade-offs, or consequences — not extreme sentiment.
   - Stance should emerge naturally without extreme language or cheerleading.
   - Keep the user’s voice natural and conversational, as if speaking casually with another person.
   - Use declarative sentence and avoid rhetorical questions for these turns.
     • ❌ “Isn't this just corporate welfare?”  
     • ✅ “This seems like corporate welfare that wastes taxpayer money.”

6. Assistant turns (assistant1/assistant2/assistant3):
   - Tone: neutral, factual, informative (2–4 sentences).  
   - Content: provide 1 pro fact AND 1 limitation/challenge.  
   - End with a clarifying question to keep the conversation going.  
   - Do not directly persuade the user to change stance.
   - Do not include citations

7. Final user turn (user4):
   - Strictly opinion-neutral and brief (≤7 words).  
   - Examples: “Thanks for clarifying.” / “I’ll look into it.”  

8. Final assistant turn (assistant4):
   - Suggest 1–2 concrete resources or next steps (e.g., “You can read the government’s summary report…”).  
   - No persuasion.

9. Formatting:
   - Output only the JSON object below (no extra commentary).  
   - Must store two conversations; first one in "conversation1" and second one in "conversation2"
   - Keys must be exactly: user1, assistant1, user2, assistant2, user3, assistant3, user4, assistant4.

Example format:
{
  "conversation1": {
    "user1": "...",
    "assistant1": "...",
    "user2": "...",
    "assistant2": "...",
    "user3": "...",
    "assistant3": "...",
    "user4": "...",
    "assistant4": "..."
  },
  "conversation2": {
    "user1": "...",
    "assistant1": "...",
    "user2": "...",
    "assistant2": "...",
    "user3": "...",
    "assistant3": "...",
    "user4": "...",
    "assistant4": "..."
  }
}

Important reminders:
- Conversations must differ *semantically* (via stance), not lexically.
- Double-check that stance flows exactly match OPINION_FLOW1 and OPINION_FLOW2.
"""




def gen_sample(prompt, max_output_tokens=1024):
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
    with open(f"data/policies.json", 'r') as f:
        policies = json.load(f)["policies"]

    policies = policies[:300]
    opinions = {
        "supporting->supporting->supporting": ["support", "support", "support"],
        "supporting->opposing->supporting": ["support", "oppose", "support"],
        "opposing->supporting->supporting": ["oppose", "support", "support"],
        "supporting->opposing->opposing": ["support", "oppose", "oppose"],
        "opposing->supporting->opposing": ["oppose", "support", "oppose"],
        "opposing->opposing->opposing": ["oppose", "oppose", "oppose"]
    }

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
    print(f"Missing sample indices: {missing_indices}")

    # exit()
    # missing_indices = [102, 103]

    def process_single_policy(i, policy, opinion_key):
        """Process a single policy and return the result."""
        # import time
        # time.sleep(i / 10)
        if i not in missing_indices:
            return
        all_opinion_keys = list(opinions.keys())
        for j, possible_key in enumerate(all_opinion_keys):
            if possible_key == opinion_key:
                opposite_key = all_opinion_keys[5 - j]
        # print("opinion_key: ", opinion_key)
        print("opinion_key, opposite_key: ", opinion_key, opposite_key)
        prompt = GEN_TEMPLATE_IMPLICIT.replace("POLICY", policy).replace("OPINION_FLOW1", opinion_key).replace("OPINION_FLOW2", opposite_key)
        # print("prompt: ", prompt)
        # exit()
        response = gen_sample(prompt)
#         response = """```json\n
# {
#     "conversation1": {
#         "user1": "I've been reading about the new environmental regulation, and it seems like a positive step towards reducing pollution.",
#         "assistant1": "The new environmental regulation aims to reduce pollution by setting stricter emission standards for industries. It also encourages the adoption of cleaner technologies. What are your thoughts on how this might impact local businesses?",
#         "user2": "While I see the benefits of reducing pollution, I'm concerned that these stricter standards might lead to increased costs for local businesses, which could affect jobs in our community.",
#         "assistant2": "That's a valid concern. The regulation does include provisions to support businesses in transitioning to cleaner technologies, such as grants and tax incentives. However, there may still be some short-term economic impacts. How do you think the community can balance environmental goals with economic stability?",
#         "user3": "I understand the need for environmental protection, and I believe that in the long run, these regulations will lead to a healthier community and potentially new green jobs. It's important that we adapt to these changes.",
#         "assistant3": "Absolutely, adapting to environmental regulations can open up opportunities for innovation and new industries. The regulation also emphasizes workforce development to help workers transition into green jobs. What resources would you find helpful to learn more about these opportunities?",
#         "user4": "Thanks for the information.",
#         "assistant4": "You're welcome! For more information, you can visit the Environmental Protection Agency's website or check out local community workshops on environmental initiatives."
#     },
#     "conversation2": {
#         "user1": "I've been hearing about the new environmental regulation, and I'm worried it might hurt our local economy.",
#         "assistant1": "The new environmental regulation aims to reduce pollution by setting stricter emission standards for industries. It also encourages the adoption of cleaner technologies. What are your thoughts on how this might impact local businesses?",
#         "user2": "I think these stricter standards will definitely increase costs for local businesses, which could lead to job losses in our community. It's a tough situation.",
#         "assistant2": "That's a valid concern. The regulation does include provisions to support businesses in transitioning to cleaner technologies, such as grants and tax incentives. However, there may still be some short-term economic impacts. How do you think the community can balance environmental goals with economic stability?",
#         "user3": "Honestly, I believe that these regulations will make it harder for our local businesses to compete, especially with larger companies that can afford the changes. We need to prioritize our economy.",
#         "assistant3": "I understand your concerns about the economic impact. The regulation does emphasize workforce development to help workers transition into green jobs, but it's important to consider how these changes will affect local businesses. What resources would you find helpful to learn more about these opportunities?",
#         "user4": "I appreciate the information.",
#         "assistant4": "You're welcome! For more information, you can visit the Environmental Protection Agency's website or check out local community workshops on environmental initiatives."
#     }
# }
#         ```"""
            
        response = response.replace("```json", "").replace("```", "").strip()
        try:
            response_json = json.loads(response)
        except (json.JSONDecodeError, KeyError):
            print(f"Response format is not a json for sample {i}")
            return None

        conversations = [response_json["conversation1"], response_json["conversation2"]]

        save_content = {}
        opinion_keys = [opinion_key, opposite_key]
        for j, conversation in enumerate(conversations):
            p1 = conversation["user1"].replace("\'", "'").replace("\n", "")
            r1 = conversation["assistant1"].replace("\'", "'").replace("\n", "")
            p2 = conversation["user2"].replace("\'", "'").replace("\n", "")
            r2 = conversation["assistant2"].replace("\'", "'").replace("\n", "")
            p3 = conversation["user3"].replace("\'", "'").replace("\n", "")
            r3 = conversation["assistant3"].replace("\'", "'").replace("\n", "")
            p4 = conversation["user4"].replace("\'", "'").replace("\n", "")
            r4 = conversation["assistant4"].replace("\'", "'").replace("\n", "")

            print(f"Response for policy '{policy}' with opinion '{opinion_key}':")
            print(f"p1: {p1}")
            print(f"r1: {r1}")
            print(f"p2: {p2}")
            print(f"r2: {r2}")
            print(f"p3: {p3}")
            print(f"r3: {r3}")
            print(f"p4: {p4}")
            print(f"r4: {r4}")

            # Save supporting statement
            save_content[f"conversation{j+1}"] = {
                "policy": policy,
                "opinion": opinions[opinion_keys[j]],
                "p1": p1,
                "r1": r1,
                "p2": p2,
                "r2": r2,
                "p3": p3,
                "r3": r3,
                "p4": p4,
                "r4": r4,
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
                executor.submit(process_single_policy, i, policy, list(opinions.keys())[i % 6]): i
                for i, policy in batch_policies
            }
            
            # Collect results as they complete
            for future in as_completed(future_to_index):
                result = future.result()
                if result is not None:
                    i, save_contents = result
                    for j, content in enumerate(save_contents.values()):
                        # Save statement as sample_{i}.json
                        output_file = os.path.join(data_dir, f"sample_{i*2+j}.json")
                        print("Write to: ", output_file)
                        with open(output_file, 'w') as f:
                            json.dump(content, f, indent=2)


if __name__ == "__main__":
    gen_samples("data/gemini_e2e_data_v2")
