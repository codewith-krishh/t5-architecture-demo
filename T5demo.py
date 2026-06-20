from transformers import AutoTokenizer, AutoModelForSeq2SeqLM
import torch

# SETUP: Load model once and reuse it
model_name = "t5-small"
device = "cuda" if torch.cuda.is_available() else "cpu"
print(f"Using device: {device}")
print(f"Loading {model_name}...\n")
tokenizer = AutoTokenizer.from_pretrained(model_name)
model = AutoModelForSeq2SeqLM.from_pretrained(model_name).to(device)

def t5_generate(prefix_and_text: str, max_new_tokens: int=80) -> str:

  """
    Core generate function — notice how the prefix is just part of the input string.
    This is the text-to-text framing: T5 doesn't have separate task heads.
  """
  input_ids = tokenizer(
      prefix_and_text,
      return_tensors="pt",
      truncation=True,
      max_length=512
  ).input_ids.to(device)

  output_ids = model.generate(
      input_ids,
      max_new_tokens=max_new_tokens,
      num_beams=4,                # Beam search: explore 4 candidate sequences at once
      early_stopping=True         # Stop when all beams hit EOS token
  )
  return tokenizer.decode(output_ids[0], skip_special_tokens=True)


# DEMO 1: TEXT-TO-TEXT FRAMING — same model, different prefixes
print("DEMO 1: TEXT-TO-TEXT FRAMING")
print("The same model handles different tasks via prefixes.")

saas_sentence = "The product has terrible onboarding but the core feature is genuinely useful once you figure it out."

tasks = [
    ("summarize", saas_sentence),
    ("translate English to French", saas_sentence),
    ("translate English to German", saas_sentence),
]

for task, text in tasks:
  full_input = f"{task}: {text}"
  output = t5_generate(full_input)
  print(f"\nTask Prefix : {task}")
  print(f"Input       : {text}")
  print(f"Output      : {output}")
 
print()



# DEMO 2: SUMMARIZATION — the SaaS use case angle
print("DEMO 2: SUMMARIZATION")
print("Realistic SaaS scenario: summarize a customer support ticket")

support_ticket = """
Hi, I've been having serious issues with the dashboard since last Tuesday's update.
Every time I try to export reports to CSV, the file either downloads empty or doesn't
download at all. I've tried Chrome, Firefox, and Edge — same problem on all browsers.
My team relies on these exports for our weekly investor update and we're blocked right now.
I already cleared cache, disabled extensions, and tried incognito mode. Nothing works.
This is urgent. We're a paying customer on the Business plan ($299/month) and this is
the third bug in two months. If this isn't fixed by EOD Friday we'll have to seriously
reconsider our subscription.
"""
summary = t5_generate(f"summarize: {support_ticket}", max_new_tokens=60)
print(f"\nOriginal ticket ({len(support_ticket)} chars):")
print(support_ticket.strip())
print(f"\nT5 Summary:")
print(summary)
print(f"\n💡 Client pitch angle: This is exactly 'customer feedback automation'.")
print("   A SaaS founder with 500 support tickets/day would pay for this.")


# DEMO 3: TRANSLATION — understanding cross-attention
print()
print("DEMO 3: TRANSLATION")
print("Encoder-decoder cross-attention in action")

sentences = [
    ("English to French", "translate English to French",
     "Artificial intelligence is transforming how companies build software products."),
 
    ("English to German", "translate English to German",
     "Our support chatbot handles customer queries automatically, saving 10 hours per week."),
 
    ("English to Romanian", "translate English to Romanian",
     "Machine learning models can be fine-tuned on custom data in just a few hours."),
]

for label, prefix, text in sentences:
  output = t5_generate(f"{prefix}: {text}", max_new_tokens=60)
  output = t5_generate(f"{prefix}: {text}", max_new_tokens=60)
  print(f"\n{label}:")
  print(f"  Input  : {text}")
  print(f"  Output : {output}")



# DEMO 4: TOKENIZATION INSPECTION
# Reveals how T5 tokenizes the prefix vs the content
print()
print("DEMO 4: TOKENIZATION INSPECTION")
print("How T5 sees the task prefix vs the content")
sample = "summarize: The product has great features but poor documentation."
tokens = tokenizer.tokenize(sample)
token_ids = tokenizer(sample)["input_ids"]

print(f"\nFull input: '{sample}'")
print(f"\nTokens: {tokens}")
print(f"\nToken IDs: {token_ids}")
print(f"\nNotice: 'summarize' and ':' are tokenized separately from the content.")
print("T5 learned during pretraining that these prefixes are task instructions.")
