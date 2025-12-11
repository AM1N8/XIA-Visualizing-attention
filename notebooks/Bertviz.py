from transformers import AutoTokenizer, AutoModel, utils
import json
import os

utils.logging.set_verbosity_error()

model_name = "microsoft/xtremedistil-l12-h384-uncased"
input_text = "The cat sat on the mat"

# Load model & tokenizer
model = AutoModel.from_pretrained(model_name, output_attentions=True)
tokenizer = AutoTokenizer.from_pretrained(model_name)

# Tokenize input
inputs = tokenizer.encode(input_text, return_tensors='pt')
outputs = model(inputs)
attention = outputs[-1]  # tuple of layers
tokens = tokenizer.convert_ids_to_tokens(inputs[0])

# Convert PyTorch tensors to lists
attention_list = [layer_attn[0].detach().numpy().tolist() for layer_attn in attention]

# Prepare a simple JSON file with tokens + attention
attention_data = {
    "tokens": tokens,
    "attention": attention_list
}

# Save JSON (can be used by D3.js or your own HTML template)
with open("attention_viz.json", "w", encoding="utf-8") as f:
    json.dump(attention_data, f, indent=2)

print(f"Saved attention JSON to {os.path.abspath('attention_viz.json')}")
