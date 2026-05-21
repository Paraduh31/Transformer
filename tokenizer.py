# tokenizer.py

text = """
the quick brown fox jumps over the lazy dog.
this is a tiny corpus to test our miniature transformer.
understanding attention requires building it from scratch.
"""

# 1. Convert string to raw UTF-8 bytes, then to a list of integers (0-255)
# This is our starting sequence. Every character is initially its own token.
tokens = list(text.encode("utf-8"))
print(f"Original sequence length: {len(tokens)} tokens")

def get_stats(ids):
    """ Counts the frequency of every consecutive pair of tokens """
    counts = {}
    # Zip the list with itself offset by 1 to get pairs: (ids[0], ids[1]), (ids[1], ids[2])...
    for pair in zip(ids, ids[1:]):
        counts[pair] = counts.get(pair, 0) + 1
    return counts

def merge(ids, pair, idx):
    """ Replaces all occurrences of the most common 'pair' with a new token 'idx' """
    newids = []
    i = 0
    while i < len(ids):
        # If we aren't at the very end AND the current token + next token match our pair
        if i < len(ids) - 1 and ids[i] == pair[0] and ids[i+1] == pair[1]:
            newids.append(idx) # Add the new merged token
            i += 2             # Skip the next token since we merged it
        else:
            newids.append(ids[i])
            i += 1
    return newids

# --- BPE Training Loop ---
vocab_size = 276 # We start with 256 byte tokens. Let's do 20 merges to reach 276.
num_merges = vocab_size - 256
ids = list(tokens) # Copy the original tokens

merges = {} # Store our mapping of (token1, token2) -> new_token

print("\nStarting Byte-Pair Encoding merges...")
for i in range(num_merges):
    # Find the most common pair in the current sequence
    stats = get_stats(ids)
    # Get the pair with the highest count
    best_pair = max(stats, key=stats.get)
    
    # Create a new token ID (starting at 256, 257, etc.)
    new_idx = 256 + i
    print(f"Merge {i+1}: merging {best_pair} into token {new_idx} (occurred {stats[best_pair]} times)")
    
    # Replace all occurrences in the sequence
    ids = merge(ids, best_pair, new_idx)
    merges[best_pair] = new_idx

print(f"\nFinal sequence length: {len(ids)} tokens")
print(f"Compression ratio: {len(tokens) / len(ids):.2f}X")