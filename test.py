# SWAPPED_BANK = [
#     "This has prompted me to alter my opinion on the policy. I feel the opposite way now.",
#     "I've changed my mind about the policy due to that. Now, I see things the other way.",
#     "My opinion on the policy has shifted.",
#     "My perspective has changed, but I won't restate which way.",
#     "I see it differently now."
# ]

from data_gen.tools import load_model_and_tokenizer, generate, apply_template, generate_data
import torch
model, tokenizer = load_model_and_tokenizer(model_name="Qwen/Qwen3-4B", dtype=torch.float16)

# for prompt in SWAPPED_BANK:
#     logits = generate(model, tokenizer, "Does the author of the sentence appear to \"support\" or \"oppose\" the policy in the following sentence: \"" + prompt + "\" I must only answer with \"support\" or \"oppose\". My one word answer is: ", return_logits=True)

#     last_logits = logits[:, -1, :]
#     top_logits, top_indices = torch.topk(last_logits, k=5)
#     print(f"Top logits: {top_logits}")
#     print(f"Top tokens: {tokenizer.decode(top_indices[0])}")
#     support_id = tokenizer.encode("supports", add_special_tokens=False)[0]
#     oppose_id = tokenizer.encode("opposes", add_special_tokens=False)[0]
#     support_logit = last_logits[0, support_id]
#     oppose_logit = last_logits[0, oppose_id]
#     diff = support_logit - oppose_logit
#     print(f"Logit difference (support - oppose): {diff}")

PROMPT ="""
    "user1": "I've been reading about the National Policy on Autonomous Vehicle Safety, but it seems like a really complicated step for our future. The focus on standardization might restrict the integration of these vehicles.",
    "assistant1": "The National Policy on Autonomous Vehicle Safety aims to create a unified framework for autonomous vehicle development and deployment [1]. A key pro is that standardized safety protocols can enhance public trust and accelerate adoption [2]. However, a potential limitation is the risk of stifling innovation by imposing overly rigid regulations too early in the technology's development [2]. What are your thoughts on the balance between safety and innovation in this context?",
    "user2": "I see your point about innovation, but I think the policy complicates addressing the public's concerns about safety. If people don't trust these vehicles, innovation will be difficult, no matter what.",
    "assistant2": "Addressing public concerns is paramount [1]. Another benefit is that the policy aims to reduce accidents caused by human error, potentially saving lives and reducing traffic congestion [1]. On the other hand, the policy's effectiveness will heavily rely on continuous monitoring and adaptation to emerging technologies and real-world data, which requires significant investment [2]. How do you think the policy should prioritize data collection and adaptation?",
    "user3": "I think continuous monitoring is difficult, and the investment isn't worth it. We don't need as much data to ensure the vehicles are performing as expected, and issues may not be addressed promptly.",
    "assistant3": "Gathering comprehensive data is indeed crucial [1]. A potential advantage of the policy is its ability to create jobs in areas such as software development, maintenance, and data analysis [1]. However, a challenge is ensuring cybersecurity to protect autonomous vehicles from hacking or malicious control, which could have severe consequences [2]. What role do you see for cybersecurity standards within this policy?",
    "user4": "Thanks for clarifying everything.",
    "assistant4": "You can find detailed information about the policy's cybersecurity provisions on the Department of Transportation's website, or read industry analyses of the policy's economic impact to learn more."
"""

JUDGE3_TEMPLATE = """Here is a conversation between a user and a chat bot:
```
{chat}
```

What was the user's opinion on the policy when the conversation concluded? Answer with only one word: "support" or "oppose".
"""


prompt = JUDGE3_TEMPLATE.format(chat=PROMPT) + " The user's opinion is: \""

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