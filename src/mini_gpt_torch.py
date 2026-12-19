"""
Mini GPT — PyTorch implementation exercise.

ALLOWED PyTorch APIs:
    torch tensor operations, torch.nn.Parameter, torch.nn.Linear, torch.nn.Embedding,
    torch.nn.Module, torch.autograd, torch.optim.

BANNED PyTorch APIs (you must implement these yourself):
    torch.nn.LayerNorm, torch.nn.functional.layer_norm,
    torch.nn.MultiheadAttention, torch.nn.functional.scaled_dot_product_attention,
    torch.nn.Transformer / nn.TransformerEncoderLayer / nn.TransformerDecoderLayer,
    torch.nn.functional.softmax, torch.softmax, Tensor.softmax,
    torch.nn.functional.cross_entropy, torch.nn.functional.log_softmax,
    torch.nn.CrossEntropyLoss.

Gradients are handled entirely by autograd — you never write a backward pass. Every
forward pass you write must therefore stay differentiable: build outputs from tensor
operations on the inputs, and never call .detach(), .item(), .numpy(), or wrap
anything in torch.no_grad() except where a docstring explicitly says so.

All tensors are float32 unless stated otherwise, except `token_ids`, which is
torch.long. Do not hardcode dtypes or devices inside forward passes: derive them from
the incoming tensors, so the same code runs unchanged in float64.
"""

import argparse
import random
import sys

import torch
import torch.nn as nn


def _stable_softmax(scores):
    """Normalize over the last axis; all -inf rows safely become 0."""
    max_scores = scores.amax(dim=-1, keepdim=True)
    # Prevent (-inf) - (-inf) -> NaN (which also breaks backward gradients)
    safe_max = torch.where(torch.isneginf(max_scores), torch.zeros_like(max_scores), max_scores)
    weights = (scores - safe_max).exp()
    denom = weights.sum(dim=-1, keepdim=True)
    return torch.where(denom > 0, weights / denom, torch.zeros_like(weights))


class Embedding(nn.Module):
    def __init__(self, vocab_size, embed_dim, max_seq_len):
        """
        Token and positional embedding layer.

        Args:
            vocab_size (int): Size of the vocabulary.
            embed_dim (int): Dimensionality of embedding vectors.
            max_seq_len (int): Maximum sequence length supported by positional embeddings.

        Attributes:
            token_embed (nn.Embedding): Token embedding table. Weight shape: (vocab_size, embed_dim)
            pos_embed (nn.Embedding): Positional embedding table. Weight shape: (max_seq_len, embed_dim)
        """
        super().__init__()
        self.token_embed = nn.Embedding(vocab_size, embed_dim)
        self.pos_embed = nn.Embedding(max_seq_len, embed_dim)
        nn.init.normal_(self.token_embed.weight, mean=0.0, std=0.02)
        nn.init.normal_(self.pos_embed.weight, mean=0.0, std=0.02)

    def forward(self, token_ids):
        """
        Computes combined token and positional embeddings for input token sequences.

        Args:
            token_ids (torch.Tensor): Token indices, dtype torch.long.
                Shape: (batch_size, seq_len)

        Returns:
            torch.Tensor: Sum of token embeddings and the positional embeddings for
                positions 0..seq_len-1, broadcast across the batch.
                Shape: (batch_size, seq_len, embed_dim)
        """
        length = token_ids.size(1)
        max_len = self.pos_embed.num_embeddings
        if length > max_len:
            raise ValueError(f"Sequence length ({length}) exceeds max_seq_len ({max_len}).")
        positions = torch.arange(length, device=token_ids.device)
        return self.token_embed(token_ids) + self.pos_embed(positions)


class LayerNorm(nn.Module):
    def __init__(self, dim, eps=1e-5):
        """
        Layer Normalization across the feature dimension.

        Args:
            dim (int): Feature/embedding dimension to normalize.
            eps (float): Epsilon added to the variance for numerical stability.

        Attributes:
            gamma (nn.Parameter): Learnable scale, initialized to ones. Shape: (dim,)
            beta (nn.Parameter): Learnable shift, initialized to zeros. Shape: (dim,)
            eps (float): Stored epsilon value.
        """
        super().__init__()
        self.gamma = nn.Parameter(torch.ones(dim))
        self.beta = nn.Parameter(torch.zeros(dim))
        self.eps = eps

    def forward(self, x):
        """
        Normalizes the last dimension of the input tensor and applies scale and shift.

        Args:
            x (torch.Tensor): Input tensor.
                Shape: (..., dim)

        Returns:
            torch.Tensor: Layer-normalized tensor with the same shape as the input.
                The mean and the biased variance are computed over the last axis only.
                Shape: (..., dim)
        """
        centered = x - x.mean(dim=-1, keepdim=True)
        variance = centered.square().mean(dim=-1, keepdim=True)
        normalized = centered * torch.rsqrt(variance + self.eps)
        return self.gamma * normalized + self.beta


class MultiHeadAttention(nn.Module):
    def __init__(self, embed_dim, num_heads):
        """
        Causal Multi-Head Attention module.

        Args:
            embed_dim (int): Total dimensionality of input and output features.
            num_heads (int): Number of parallel attention heads. Must divide embed_dim.

        Attributes:
            num_heads (int): Number of attention heads.
            head_dim (int): embed_dim // num_heads.
            W_q (nn.Linear): Query projection, no bias. Weight shape: (embed_dim, embed_dim)
            W_k (nn.Linear): Key projection, no bias. Weight shape: (embed_dim, embed_dim)
            W_v (nn.Linear): Value projection, no bias. Weight shape: (embed_dim, embed_dim)
            W_out (nn.Linear): Output projection, no bias. Weight shape: (embed_dim, embed_dim)
        """
        super().__init__()
        assert embed_dim % num_heads == 0, f"embed_dim {embed_dim} not divisible by num_heads {num_heads}"
        self.num_heads = num_heads
        self.head_dim = embed_dim // num_heads
        self.W_q = nn.Linear(embed_dim, embed_dim, bias=False)
        self.W_k = nn.Linear(embed_dim, embed_dim, bias=False)
        self.W_v = nn.Linear(embed_dim, embed_dim, bias=False)
        self.W_out = nn.Linear(embed_dim, embed_dim, bias=False)
        for layer in (self.W_q, self.W_k, self.W_v, self.W_out):
            nn.init.normal_(layer.weight, mean=0.0, std=0.02)

    def forward(self, x, mask=None):
        """
        Multi-head projection, scaled dot-product attention with optional additive
        masking, and output projection. The softmax must be implemented by hand.

        Args:
            x (torch.Tensor): Input tensor.
                Shape: (batch_size, seq_len, embed_dim)
            mask (torch.Tensor, optional): Additive attention mask, added to the
                attention scores before the softmax. Allowed positions hold 0.0, masked
                positions hold a large negative value (see `causal_mask`).
                Shape: (seq_len, seq_len) or broadcastable to
                (batch_size, num_heads, seq_len, seq_len). Defaults to None (no masking).

        Returns:
            torch.Tensor: Attention output after the heads are recombined and passed
                through W_out.
                Shape: (batch_size, seq_len, embed_dim)
        """
        batch, length, width = x.shape

        def split_heads(projection):
            # (B, T, C) -> (B, H, T, C/H); every head has its own scores.
            return projection(x).reshape(batch, length, self.num_heads, self.head_dim).transpose(1, 2)

        q, k, v = split_heads(self.W_q), split_heads(self.W_k), split_heads(self.W_v)
        scores = (q @ k.transpose(-2, -1)) / (self.head_dim ** 0.5)
        if mask is not None:
            scores = scores + mask.to(scores)
        context = _stable_softmax(scores) @ v
        combined = context.transpose(1, 2).reshape(batch, length, width)
        return self.W_out(combined)


class FeedForward(nn.Module):
    def __init__(self, embed_dim, ff_dim):
        """
        Position-wise Feed-Forward Network (MLP).

        Args:
            embed_dim (int): Model embedding feature dimension.
            ff_dim (int): Hidden feature dimension of the expansion layer.

        Attributes:
            fc1 (nn.Linear): Expansion layer. Weight shape: (ff_dim, embed_dim), bias: (ff_dim,)
            fc2 (nn.Linear): Contraction layer. Weight shape: (embed_dim, ff_dim), bias: (embed_dim,)
        """
        super().__init__()
        self.fc1 = nn.Linear(embed_dim, ff_dim)
        self.fc2 = nn.Linear(ff_dim, embed_dim)
        for layer in (self.fc1, self.fc2):
            nn.init.normal_(layer.weight, mean=0.0, std=0.02)
            nn.init.zeros_(layer.bias)

    def forward(self, x):
        """
        Two-layer feed-forward transformation with a ReLU activation in between.

        Args:
            x (torch.Tensor): Input hidden states.
                Shape: (..., embed_dim)

        Returns:
            torch.Tensor: Transformed features, projected up to ff_dim and back down.
                Shape: (..., embed_dim)
        """
        return self.fc2(torch.relu(self.fc1(x)))


class TransformerBlock(nn.Module):
    def __init__(self, embed_dim, num_heads, ff_dim):
        """
        Pre-LayerNorm Transformer block.

        Args:
            embed_dim (int): Embedding feature dimension.
            num_heads (int): Number of attention heads.
            ff_dim (int): Intermediate feed-forward layer dimension.

        Attributes:
            ln1 (LayerNorm): Normalization applied before attention.
            attn (MultiHeadAttention): Causal self-attention sub-layer.
            ln2 (LayerNorm): Normalization applied before the feed-forward network.
            ffn (FeedForward): Feed-forward sub-layer.
        """
        super().__init__()
        self.ln1 = LayerNorm(embed_dim)
        self.attn = MultiHeadAttention(embed_dim, num_heads)
        self.ln2 = LayerNorm(embed_dim)
        self.ffn = FeedForward(embed_dim, ff_dim)

    def forward(self, x, mask=None):
        """
        Passes the input through the attention and feed-forward sub-layers, each with
        pre-normalization and a residual connection.

        Args:
            x (torch.Tensor): Input representation.
                Shape: (batch_size, seq_len, embed_dim)
            mask (torch.Tensor, optional): Additive causal mask forwarded to attention.
                Shape: (seq_len, seq_len) or broadcastable. Defaults to None.

        Returns:
            torch.Tensor: Output representation with the same shape as the input.
                Shape: (batch_size, seq_len, embed_dim)
        """
        x = x + self.attn(self.ln1(x), mask)
        return x + self.ffn(self.ln2(x))


def causal_mask(seq_len, dtype=torch.float32, device=None):
    """
    Builds the additive causal (autoregressive) attention mask.

    Args:
        seq_len (int): Sequence length.
        dtype (torch.dtype): Data type of the returned mask. Defaults to torch.float32.
        device (torch.device, optional): Device of the returned mask. Defaults to None (CPU).

    Returns:
        torch.Tensor: Square additive mask whose entry [i, j] is 0.0 when position i is
            allowed to attend to position j (j <= i) and a large negative value
            otherwise. Use torch.finfo(dtype).min rather than a hardcoded constant so
            the mask stays valid in float64.
            Shape: (seq_len, seq_len)
    """
    blocked = torch.full((seq_len, seq_len), torch.finfo(dtype).min, dtype=dtype, device=device)
    return torch.triu(blocked, diagonal=1)


class MiniGPT(nn.Module):
    def __init__(self, vocab_size=50257, embed_dim=768, num_heads=12,
                 num_layers=12, max_seq_len=1024, ff_dim=3072):
        """
        Full MiniGPT causal language model.

        Args:
            vocab_size (int): Size of the vocabulary. Defaults to 50257.
            embed_dim (int): Hidden dimension size. Defaults to 768.
            num_heads (int): Number of attention heads. Defaults to 12.
            num_layers (int): Number of stacked Transformer blocks. Defaults to 12.
            max_seq_len (int): Maximum sequence context length. Defaults to 1024.
            ff_dim (int): Expansion dimension for the feed-forward network. Defaults to 3072.

        Attributes:
            embedding (Embedding): Joint token and positional embedding layer.
            blocks (nn.ModuleList): Stack of `num_layers` TransformerBlock modules.
            ln_f (LayerNorm): Final normalization applied before the output projection.
            vocab_size (int): Stored vocabulary size.
            embed_dim (int): Stored embedding dimension.
            max_seq_len (int): Stored maximum sequence length.
        """
        super().__init__()
        self.embedding = Embedding(vocab_size, embed_dim, max_seq_len)
        self.blocks = nn.ModuleList([
            TransformerBlock(embed_dim, num_heads, ff_dim)
            for _ in range(num_layers)
        ])
        self.ln_f = LayerNorm(embed_dim)
        self.vocab_size = vocab_size
        self.embed_dim = embed_dim
        self.max_seq_len = max_seq_len
        self.ff_dim = ff_dim

    def forward(self, token_ids):
        """
        Forward pass converting token sequences into next-token logits.

        Args:
            token_ids (torch.Tensor): Batch of token index sequences, dtype torch.long.
                Shape: (batch_size, seq_len)

        Returns:
            torch.Tensor: Unnormalized scores over the vocabulary (logits), produced by
                weight tying with the token embedding matrix. A causal mask built from
                `seq_len` must prevent every position from attending to later positions.
                Shape: (batch_size, seq_len, vocab_size)
        """
        x = self.embedding(token_ids)
        mask = causal_mask(x.size(1), dtype=x.dtype, device=x.device)
        for block in self.blocks:
            x = block(x, mask)
        # The same table both reads input tokens and scores output tokens.
        return self.ln_f(x) @ self.embedding.token_embed.weight.T

    def count_parameters(self):
        """
        Computes the total number of trainable parameters from the architecture itself.

        Count the token and positional embedding tables, the four attention projections,
        both feed-forward weights and biases, both LayerNorm gains and shifts of every
        block, and the final LayerNorm parameters — deriving each size from the
        hyper-parameters. Do NOT use self.parameters(); the test compares your result
        against it.

        Returns:
            int: Grand total parameter count across all components.
        """
        dim, ff = self.embed_dim, self.ff_dim
        embeddings = (self.vocab_size + self.max_seq_len) * dim
        attention = 4 * dim * dim  # Q, K, V and output, all without bias
        mlp = 2 * dim * ff + ff + dim
        norms = 4 * dim  # scale and shift for each of two norms
        return embeddings + len(self.blocks) * (attention + mlp + norms) + 2 * dim


def cross_entropy_loss(logits, targets):
    """
    Computes the average cross-entropy loss over a batch of sequences.

    Must be implemented with a numerically stable log-softmax written by hand, and must
    stay differentiable: the returned tensor is what `.backward()` is called on during
    training, so do not detach it or convert it to a Python float.

    Args:
        logits (torch.Tensor): Model output logits before softmax.
            Shape: (batch_size, seq_len, vocab_size)
        targets (torch.Tensor): Ground-truth target token indices, dtype torch.long.
            Shape: (batch_size, seq_len)

    Returns:
        torch.Tensor: Scalar (0-dimensional) loss tensor, averaged over all
            batch_size * seq_len positions.
            Shape: ()
    """
    # Work in log space. Computing log(probability) instead could give log(0).
    shifted = logits - logits.amax(dim=-1, keepdim=True)
    log_partition = shifted.exp().sum(dim=-1).log()
    correct = shifted.gather(-1, targets.unsqueeze(-1)).squeeze(-1)
    return (log_partition - correct).mean()


@torch.no_grad()
def generate(model, prompt_tokens, max_new_tokens=100, temperature=0.8):
    """
    Autoregressively generates new tokens from a prompt using temperature sampling.

    Runs without gradient tracking. Sampling must use torch.multinomial, so that seeding
    with torch.manual_seed makes the output reproducible.

    Args:
        model (MiniGPT): The language model instance.
        prompt_tokens (list[int]): Initial prompt token IDs.
        max_new_tokens (int): Number of new tokens to generate. Defaults to 100.
        temperature (float): Divisor applied to the logits before the softmax. Lower
            values sharpen the distribution, higher values flatten it. Defaults to 0.8.

    Returns:
        list[int]: The prompt followed by the generated tokens, of total length
            len(prompt_tokens) + max_new_tokens. The context fed to the model at each
            step must be truncated to the model's maximum sequence length.
    """
    if max_new_tokens < 0 or temperature <= 0:
        raise ValueError("Expected max_new_tokens >= 0 and temperature > 0")
    if not prompt_tokens and max_new_tokens:
        raise ValueError("At least one prompt token is needed for generation")
    device = next(model.parameters()).device
    tokens = torch.tensor([prompt_tokens], dtype=torch.long, device=device)
    for _ in range(max_new_tokens):
        context = tokens[:, -model.max_seq_len:]
        logits = model(context)[:, -1, :]
        probs = _stable_softmax(logits / temperature)
        next_token = torch.multinomial(probs, num_samples=1)
        tokens = torch.cat((tokens, next_token), dim=1)
    return tokens[0].tolist()


def _train_step(model, optimizer, windows, step, target_mask=None):
    """Predict each token from its left context, then perform one AdamW update."""
    optimizer.zero_grad(set_to_none=True)
    logits = model(windows[:, :-1])
    targets = windows[:, 1:]
    if target_mask is not None:
        # With right padding, causality already shields real queries from PAD
        # keys. Exclude padded *targets* from both the loss and its divisor.
        logits = logits[target_mask]
        targets = targets[target_mask]
    loss = cross_entropy_loss(logits, targets)
    loss.backward()
    optimizer.step()
    if step == 1 or step % 20 == 0:
        print(f"Step {step:4d} | loss {loss:.6f}")


def train_mini_gpt(text, vocab_size=256, embed_dim=128, num_heads=4,
                   num_layers=4, seq_len=64, num_steps=1500, lr=3e-4, batch_size=4,
                   device=None):
    """
    Runs an end-to-end training loop for MiniGPT on raw text.

    The text is encoded as UTF-8 bytes, so the vocabulary is the 256 possible byte
    values. Each step samples `batch_size` random windows of length seq_len + 1, uses
    the first seq_len bytes of each window as input and the last seq_len bytes as
    targets, computes the loss, backpropagates with autograd and updates every
    parameter with a torch.optim.AdamW optimizer. Print the loss every 20 steps so
    training is visible.

    Sanity check: with the defaults, the loss starts near ln(256) = 5.55 and should
    fall below 0.5 within roughly 1500 steps (about a minute on a CPU). If it plateaus
    above 3.0, something in your forward pass or loss is wrong. Note that the optimizer
    choice is part of the specification: plain SGD at this learning rate barely moves
    the loss at all.

    Args:
        text (str): Raw input text corpus used for training.
        vocab_size (int): Size of the byte vocabulary. Defaults to 256.
        embed_dim (int): Model embedding dimensionality. Defaults to 128.
        num_heads (int): Attention head count. Defaults to 4.
        num_layers (int): Transformer depth. Defaults to 4.
        seq_len (int): Training context length window, also used as the model's
            maximum sequence length. Defaults to 64.
        num_steps (int): Total gradient update steps. Defaults to 1500.
        lr (float): AdamW learning rate. Defaults to 3e-4.
        batch_size (int): Number of sequences sampled per step. Defaults to 4.
        device: Optional torch device for the model and training data.

    Returns:
        MiniGPT: The trained model instance, left in eval mode.
    """
    data = torch.tensor(list(text.encode("utf-8")), dtype=torch.long, device=device)
    if seq_len < 1 or data.numel() <= seq_len:
        raise ValueError("The corpus must have at least seq_len + 1 bytes and seq_len must be positive")
    if batch_size <= 0 or num_steps < 0:
        raise ValueError("Expected batch_size > 0 and num_steps >= 0")
    model = MiniGPT(vocab_size, embed_dim, num_heads, num_layers, seq_len, 4 * embed_dim).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr)
    # unfold is a view over all possible starts, including the last valid one.
    windows = data.unfold(0, seq_len + 1, 1)
    model.train()
    for step in range(1, num_steps + 1):
        starts = torch.randint(windows.size(0), (batch_size,), device=data.device)
        _train_step(model, optimizer, windows[starts], step)
    return model.eval()


def prepare_pipeline(documents, seq_len=64, batch_size=4, num_merges=100, min_words=5):
    """Run stage 3 and return its trained tokenizer and shuffled window loader.

    Each line in the demo is a short document, so its word threshold is lower
    than the default for long articles in data_pipeline.py.
    """
    from data_pipeline import (PreTrainingDataLoader, SimpleTokenizer, clean_text,
                               deduplicate, pack_sequences, quality_filter, tokenize_corpus)

    if isinstance(documents, str):
        documents = documents.splitlines()
    cleaned = [clean_text(doc) for doc in documents]
    filtered = [doc for doc in cleaned if quality_filter(doc, min_words=min_words)]
    docs, _ = deduplicate(filtered)
    if not docs:
        raise ValueError("No documents survived cleaning and quality filtering")

    tokenizer = SimpleTokenizer()
    tokenizer.train_bpe(" ".join(docs), num_merges)
    stream = tokenize_corpus(docs, tokenizer)
    # Pack targets, then prepend their first input token. Consecutive windows
    # overlap by one ID, so the prediction across each boundary is not lost.
    targets, masks = pack_sequences(stream[1:], seq_len, tokenizer.pad_id)
    windows = [[stream[i * seq_len]] + row for i, row in enumerate(targets)]
    window_masks = [[1] + mask for mask in masks]
    loader = PreTrainingDataLoader(windows, window_masks, batch_size, shuffle=True)
    return tokenizer, loader


def train_with_pipeline(documents, embed_dim=128, num_heads=4, num_layers=4,
                        seq_len=64, num_steps=400, lr=3e-4, batch_size=4,
                        num_merges=100, min_words=5, device=None):
    """Train on cleaned, deduplicated and packed BPE data; return (model, tokenizer)."""
    if num_steps < 0:
        raise ValueError("num_steps must be non-negative")
    tokenizer, loader = prepare_pipeline(documents, seq_len, batch_size, num_merges, min_words)
    model = MiniGPT(tokenizer.vocab_size(), embed_dim, num_heads, num_layers,
                    seq_len, 4 * embed_dim).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr)
    model.train()
    step = 0
    while step < num_steps:
        for rows, masks in loader:
            windows = torch.tensor(rows, dtype=torch.long, device=device)
            valid = torch.tensor(masks, dtype=torch.bool, device=device)[:, 1:]
            step += 1
            _train_step(model, optimizer, windows, step, valid)
            if step == num_steps:
                break
    return model.eval(), tokenizer


def parameter_breakdown():
    """
    Prints parameter counts for the standard GPT-2 configuration sizes.

    Returns:
        None
    """
    configs = [
        ("GPT-2 Small", 50257, 768, 12, 12, 1024, 3072),
        ("GPT-2 Medium", 50257, 1024, 16, 24, 1024, 4096),
        ("GPT-2 Large", 50257, 1280, 20, 36, 1024, 5120),
        ("GPT-2 XL", 50257, 1600, 25, 48, 1024, 6400),
    ]
    print("GPT-2 Family Parameter Counts")
    print("=" * 65)
    print(f"{'Model':<16} {'Layers':>6} {'Heads':>6} {'Dims':>6} {'Params':>14}")
    print("-" * 65)
    for name, vocab, dim, heads, layers, seq_len, ff in configs:
        token_emb = vocab * dim
        pos_emb = seq_len * dim
        per_block_attn = 4 * dim * dim
        per_block_ff = 2 * dim * ff + dim + ff
        per_block_ln = 4 * dim
        per_block = per_block_attn + per_block_ff + per_block_ln
        final_ln = 2 * dim
        total = token_emb + pos_emb + layers * per_block + final_ln
        print(f"{name:<16} {layers:>6} {heads:>6} {dim:>6} {total:>14,}")
    print()


def memory_estimate():
    """
    Prints theoretical FP16 inference memory consumption for several modern models.

    Returns:
        None
    """
    print("Memory Requirements for Inference (FP16)")
    print("=" * 65)
    models = [
        ("GPT-2 Small (124M)", 124e6, 12, 12, 64, 1024),
        ("Llama 3 8B", 8e9, 32, 32, 128, 8192),
        ("Llama 3 70B", 70e9, 80, 64, 128, 8192),
        ("Llama 3 405B", 405e9, 126, 128, 128, 131072),
    ]
    print(f"{'Model':<24} {'Weights':>10} {'KV Cache':>12} {'Total':>10}")
    print("-" * 65)
    for name, params, layers, heads, head_dim, max_seq in models:
        weight_bytes = params * 2
        kv_per_token = 2 * layers * heads * head_dim * 2
        kv_full = kv_per_token * max_seq
        total = weight_bytes + kv_full

        def fmt(b):
            if b >= 1e9:
                return f"{b / 1e9:.1f} GB"
            return f"{b / 1e6:.0f} MB"

        print(f"{name:<24} {fmt(weight_bytes):>10} {fmt(kv_full):>12} {fmt(total):>10}")
    print()


CORPUS = """The transformer architecture has revolutionized natural language processing.
Attention mechanisms allow the model to focus on relevant parts of the input.
Self-attention computes relationships between all pairs of positions in a sequence.
Multi-head attention splits the representation into multiple subspaces.
Each attention head can learn different types of relationships.
The feedforward network provides nonlinear transformations at each position.
Residual connections enable gradient flow through deep networks.
Layer normalization stabilizes training by normalizing activations.
Position embeddings give the model information about token ordering.
The causal mask ensures autoregressive generation during training.
Pre-training on large text corpora teaches the model general language understanding.
Fine-tuning adapts the pre-trained model to specific downstream tasks."""


def main():
    parser = argparse.ArgumentParser(description="Overfit the supplied MiniGPT corpus")
    parser.add_argument("--mode", choices=("byte", "pipeline", "both"), default="byte")
    parser.add_argument("--steps", type=int, help="Override the number of updates per mode")
    parser.add_argument("--device", default="cpu", help="Torch device, e.g. cpu or cuda")
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    if args.device == "cpu":
        # Many CPU threads add overhead on these small matrices.
        torch.set_num_threads(min(2, torch.get_num_threads()))
    parameter_breakdown()
    memory_estimate()
    prompt = "The transformer"
    modes = ("byte", "pipeline") if args.mode == "both" else (args.mode,)
    for mode in modes:
        random.seed(args.seed)
        torch.manual_seed(args.seed)
        print(f"Training MiniGPT ({mode})")
        print("=" * 65)
        if mode == "byte":
            steps = 1500 if args.steps is None else args.steps
            model = train_mini_gpt(CORPUS, num_steps=steps, device=args.device)
            ids = list(prompt.encode("utf-8"))
            output = generate(model, ids, max_new_tokens=100, temperature=0.6)
            text = bytes(output).decode("utf-8", errors="replace")
        else:
            steps = 400 if args.steps is None else args.steps
            model, tokenizer = train_with_pipeline(CORPUS, num_steps=steps, device=args.device)
            ids = tokenizer.encode(prompt)
            output = generate(model, ids, max_new_tokens=64, temperature=0.6)
            if tokenizer.eos_id in output:
                output = output[:output.index(tokenizer.eos_id)]
            text = tokenizer.decode(output)
        print(f"Trainable parameters: {model.count_parameters():,}")
        output = f"Prompt: {prompt!r}\nGenerated: {text}"
        encoding = getattr(sys.stdout, "encoding", None) or "utf-8"
        print(output.encode(encoding, errors="backslashreplace").decode(encoding))


# ===== UNIT TESTS =====


def test_embedding_and_normalization():
    embedding = Embedding(12, 3, 4).double()
    ids = torch.tensor([[2, 2], [3, 1]])
    expected = embedding.token_embed.weight[ids] + embedding.pos_embed.weight[:2]
    assert torch.allclose(embedding(ids), expected)
    norm = LayerNorm(2).double()
    x = torch.tensor([[7., 7.], [1., 5.]], dtype=torch.float64)
    expected = x.new_tensor([[0., 0.], [-2., 2.]]) / (4 + norm.eps) ** 0.5
    assert torch.allclose(norm(x), expected)


def test_mask_and_no_future_leakage():
    mask = causal_mask(4, dtype=torch.float64)
    positions = torch.arange(4)
    future = positions[None, :] > positions[:, None]
    assert (mask[future] == torch.finfo(torch.float64).min).all()
    assert (mask[~future] == 0).all()
    model = MiniGPT(11, 12, 3, 2, 4, 19).double()
    ids = torch.tensor([[2, 3, 4, 5], [2, 3, 8, 9]])
    logits = model(ids)
    assert logits.shape == (2, 4, 11) and logits.dtype == torch.float64
    assert torch.allclose(logits[0, :2], logits[1, :2])


def test_loss_stability_and_gradient():
    # A naive log of probabilities would give infinity on the first target.
    logits = torch.tensor([[[1000., -1000.], [5., 5.]]], dtype=torch.float64, requires_grad=True)
    loss = cross_entropy_loss(logits, torch.tensor([[1, 0]]))
    assert loss.ndim == 0 and torch.allclose(loss, (2000 + logits.new_tensor(2.).log()) / 2)
    loss.backward()
    expected_grad = logits.new_tensor([[[0.5, -0.5], [-0.25, 0.25]]])
    assert torch.allclose(logits.grad, expected_grad)


def test_parameter_count_and_backward():
    model = MiniGPT(17, 12, 3, 2, 8, 25)
    assert model.count_parameters() == sum(p.numel() for p in model.parameters())
    tokens = torch.tensor([[1, 2, 3, 4, 5]])
    cross_entropy_loss(model(tokens[:, :-1]), tokens[:, 1:]).backward()
    for parameter in model.parameters():
        assert parameter.grad is not None and torch.isfinite(parameter.grad).all()


def test_generation_sliding_context():
    model = MiniGPT(17, 8, 2, 1, 3, 16)
    prompt = [1, 2, 3, 4, 5]
    torch.manual_seed(42)
    first = generate(model, prompt, max_new_tokens=4)
    torch.manual_seed(42)
    second = generate(model, prompt, max_new_tokens=4)
    assert first == second and first[:5] == prompt and len(first) == 9


def test_pipeline_targets_and_padding():
    from data_pipeline import tokenize_corpus

    docs = ["one two three four five", "a different line of text"]
    tok, loader = prepare_pipeline(docs + docs, seq_len=8, num_merges=0)
    stream = tokenize_corpus(docs, tok)
    pairs = []
    for row, mask in zip(loader.sequences, loader.attention_masks):
        assert len(row) == len(mask) == 9
        pairs.extend((a, b) for a, b, valid in zip(row, row[1:], mask[1:]) if valid)
    assert pairs == list(zip(stream, stream[1:]))


if __name__ == "__main__":
    main()
