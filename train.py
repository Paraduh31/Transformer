import torch
import matplotlib.pyplot as plt
import seaborn as sns
from model import TinyTransformer, block_size

# --- 1. Hardware Detection ---
device = 'cuda' if torch.cuda.is_available() else 'cpu'
# If you are on an Apple Silicon Mac, uncomment the next line:
# device = 'mps' if torch.backends.mps.is_available() else 'cpu'
print(f"Training on device: {device}")

# --- 2. Load the Real Dataset ---
with open('input.txt', 'r', encoding='utf-8') as f:
    text = f.read()

chars = sorted(list(set(text)))
vocab_size = len(chars)
print(f"Corpus length: {len(text)} characters.")
print(f"Vocabulary size: {vocab_size} unique characters.")

stoi = { ch:i for i,ch in enumerate(chars) }
itos = { i:ch for i,ch in enumerate(chars) }
encode = lambda s: [stoi[c] for c in s]
decode = lambda l: ''.join([itos[i] for i in l])

# Move the entire dataset to the GPU/CPU memory
data = torch.tensor(encode(text), dtype=torch.long).to(device)

def get_batch():
    ix = torch.randint(len(data) - block_size, (32,)) 
    x = torch.stack([data[i:i+block_size] for i in ix])
    y = torch.stack([data[i+1:i+block_size+1] for i in ix])
    return x, y

# --- 3. Initialize Model on Device ---
model = TinyTransformer(vocab_size).to(device)
optimizer = torch.optim.AdamW(model.parameters(), lr=1e-3)

# --- 4. The Main Training Loop ---
print("\nTraining on Shakespeare... this might take a minute or two!")
# We increased the steps to 3000 to give it time to learn
for steps in range(3000): 
    model.train()
    xb, yb = get_batch()
    logits, loss = model(xb, yb)
    
    optimizer.zero_grad(set_to_none=True)
    loss.backward()
    optimizer.step()
    
    if steps % 500 == 0:
        print(f"Step {steps:4d} | Training Loss: {loss.item():.4f}")

print("\n--- Training Complete ---")

# --- 5. Generate Shakespeare ---
model.eval()
prompt = "O Romeo, Romeo! "
# Send the starting prompt to the correct device
context = torch.tensor([encode(prompt)], dtype=torch.long, device=device)

# Let the model write the next 200 characters
print("\n--- Model Generation ---")
generated_tokens = model.generate(context, max_new_tokens=200)[0].tolist()
print(decode(generated_tokens))
print("------------------------\n")