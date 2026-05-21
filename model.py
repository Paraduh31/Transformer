import torch
import torch.nn as nn
from torch.nn import functional as F

# Hyperparameters scaled up for a deeper network
n_embd = 64        # Increased from 32 to 64
block_size = 32    # Increased context from 16 to 32
n_layer = 4        # We are stacking 4 complete Transformer blocks!
n_head = 4         # 4 attention heads per block (64 / 4 = 16 dimensions per head)
dropout = 0.1      # 10% of activations will be randomly dropped out to prevent overfitting

class Head(nn.Module):
    """ A single masked self-attention head with dropout """
    def __init__(self, head_size):
        super().__init__()
        self.key = nn.Linear(n_embd, head_size, bias=False)
        self.query = nn.Linear(n_embd, head_size, bias=False)
        self.value = nn.Linear(n_embd, head_size, bias=False)
        
        self.register_buffer('tril', torch.tril(torch.ones(block_size, block_size)))
        # Dropout layer applied directly to the attention weights matrix
        self.attn_dropout = nn.Dropout(dropout)

    def forward(self, x):
        B, T, C = x.shape
        k = self.key(x)   
        q = self.query(x) 
        
        wei = q @ k.transpose(-2, -1) * (k.shape[-1] ** -0.5) 
        wei = wei.masked_fill(self.tril[:T, :T] == 0, float('-inf'))
        wei = F.softmax(wei, dim=-1) 
        
        # Prevent any single head from over-relying on specific paths
        wei = self.attn_dropout(wei)
        
        v = self.value(x) 
        out = wei @ v     
        return out, wei

class MultiHeadAttention(nn.Module):
    """ Multiple attention heads running in parallel with residual dropout """
    def __init__(self, num_heads, head_size):
        super().__init__()
        self.heads = nn.ModuleList([Head(head_size) for _ in range(num_heads)])
        self.proj = nn.Linear(n_embd, n_embd)
        self.proj_dropout = nn.Dropout(dropout)

    def forward(self, x):
        head_outputs = [h(x)[0] for h in self.heads]
        out = torch.cat(head_outputs, dim=-1)
        out = self.proj_dropout(self.proj(out))
        return out

class FeedForward(nn.Module):
    """ Linear layer followed by a non-linearity and residual dropout """
    def __init__(self, n_embd):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(n_embd, 4 * n_embd),
            nn.ReLU(),
            nn.Linear(4 * n_embd, n_embd),
            nn.Dropout(dropout) # Standard training regularization
        )

    def forward(self, x):
        return self.net(x)

class Block(nn.Module):
    """ A Transformer block with pre-LN residual streams """
    def __init__(self, n_embd, n_heads):
        super().__init__()
        head_size = n_embd // n_heads
        self.sa = MultiHeadAttention(n_heads, head_size)
        self.ffwd = FeedForward(n_embd)
        self.ln1 = nn.LayerNorm(n_embd)
        self.ln2 = nn.LayerNorm(n_embd)

    def forward(self, x):
        # RESIDUAL CONNECTIONS (The 'x + ...' addition)
        # This creates a highway for the gradients to flow completely uninterrupted 
        # back through the stacked blocks during backpropagation.
        x = x + self.sa(self.ln1(x))
        x = x + self.ffwd(self.ln2(x))
        return x

class TinyTransformer(nn.Module):
    """ Deep scaled Decoder-only language model """
    def __init__(self, vocab_size):
        super().__init__()
        self.token_embedding_table = nn.Embedding(vocab_size, n_embd)
        self.position_embedding_table = nn.Embedding(block_size, n_embd)
        
        # Dynamically build our deep network stack using n_layer
        self.blocks = nn.Sequential(*[Block(n_embd, n_heads=n_head) for _ in range(n_layer)])
        
        self.ln_f = nn.LayerNorm(n_embd) 
        self.lm_head = nn.Linear(n_embd, vocab_size) 

    def forward(self, idx, targets=None):
        B, T = idx.shape

        tok_emb = self.token_embedding_table(idx) 
        pos_emb = self.position_embedding_table(torch.arange(T, device=idx.device)) 
        x = tok_emb + pos_emb 
        
        x = self.blocks(x) 
        x = self.ln_f(x) 
        logits = self.lm_head(x) 

        loss = None
        if targets is not None:
            B, T, C = logits.shape
            logits = logits.view(B*T, C)
            targets = targets.view(B*T)
            loss = F.cross_entropy(logits, targets)

        return logits, loss

    def generate(self, idx, max_new_tokens):
        for _ in range(max_new_tokens):
            idx_cond = idx[:, -block_size:]
            logits, _ = self(idx_cond)
            logits = logits[:, -1, :] 
            probs = F.softmax(logits, dim=-1)
            idx_next = torch.multinomial(probs, num_samples=1)
            idx = torch.cat((idx, idx_next), dim=1)
        return idx