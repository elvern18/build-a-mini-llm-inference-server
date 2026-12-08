"""
Build a Mini LLM Inference Server

Assembled from your step-by-step solutions.
"""

import numpy as np

# Step 1 - stable_softmax
import torch 
import numpy as np
def stable_softmax(logits):
    '''
    The problem with normal softmax is numerical instability when the input logits are very large or very small.

    e.g. 
    1. if logits = [10000, -10000, 0] 
    e^10000 because `inf` in fp16/bf16/fp32 
    
    2. if logits = [-1000, -1000, -100] 
    e^-1000 tends to 0, and sum of all e^logit = 0 
    when we `xp_x / exp_x.sum(dim=-1, keepdim=True)` => results in NaN.
    hence, underflow causes NaN
    
    '''
    logits = torch.tensor(logits) 
    max_logit = logits.max(dim=-1, keepdim = True).values
    exp_logit = torch.exp(logits - max_logit) 
    probs = exp_logit / exp_logit.sum(dim=-1, keepdim=True)
    return probs.numpy()

# Step 2 - apply_temperature
def apply_temperature(logits, temperature):
    """
    scale logits array by 1/temperature to sharpen / flatten next-token distribution. 
    When temperature is positive, return the scaled logits. 
    When temperature <= 0, treat this as a greedy request 
    and return the logits unchanged so downstream argmax behavior is preserved.
    """
    
    if temperature == 0:
        return logits 

    return logits / abs(temperature)

# Step 3 - top_k_filter
import numpy as np

def top_k_filter(logits, k):
    """
    Mask logits outside the top-k per row to -inf.
    top-k per row retains their value 
    if k is >= vocab size (ie dim of row), do nothing.
    """
    
    if k >= logits.shape[-1]:
        return logits.copy()

    threshold = np.partition(logits, -k, axis=-1)[..., -k]

    return np.where(logits >= np.expand_dims(threshold, axis=-1),
                    logits,
                    -np.inf)

# Step 4 - top_p_filter
import numpy as np 
def top_p_filter(logits, p):
    """
    Given logits over a vocabulary and a probability threshold p in (0, 1], 
    keep the smallest set of tokens whose probabilities (sorted highest first) sum to at least p, 
    and mask every other entry to -inf. Works for both 1D logits of shape (V,) 
    and 2D batched logits of shape (B, V), filtering along the last axis. 
    """
    probs = stable_softmax(logits) 

    sorted_indices = np.argsort(-probs, axis=-1)
    sorted_probs = np.take_along_axis(probs, sorted_indices, axis=-1)
    cumulative_probs = np.cumsum(sorted_probs, axis=-1)

    # keep tokens until cumulative probability reaches p. sorted_keep is bool array 
    sorted_keep = cumulative_probs - sorted_probs < p

    # scatter the mask back to original token positions 
    # -> `keep` is bool array, sets `keep` values based on sorted_indices on their corresponding sorted_keep values
    # ie sorted_indices and sorted_keep are in the same order (in terms of indices)
    # then those indices in `keep` to their corresponding `sorted_keep` value 
    # this boolean array will be a mask for `logits` 
    keep = np.zeros_like(probs, dtype=bool)
    np.put_along_axis(keep, sorted_indices, sorted_keep, axis=-1)

    # mask filtered logits
    return np.where(keep, logits, -np.inf)

# Step 5 - sample_from_probs
def sample_from_probs(probs, rng):
    """
    sample a single token id from a categorical distribution `probs`.
    Args:
        `probs`: 1D numpy array of length V, whose sum(probs) = 1 
        `rng`: numpy.random.Generator 
    Returns:
        sampled index as a python int in range of [0, V) 
    """

    # rng.choice() takes in an int and samples from np.arange(n) 
    # also takes in `p` whereby they sample from that probability distribution (must sum to 1)
    
    idx = rng.choice(probs.size, p=probs)
    return int(idx)

# Step 6 - greedy_select
def greedy_select(logits):
    """
    choose index of largest logit value (and thus implicitly largest probability)
    """
    return np.argmax(logits)

# Step 7 - build_vocab
def build_vocab(corpus, special_tokens):
    
    # tokens -> int ids 
    # id-to-token list 

    special_set = set(special_tokens)
    unique_chars = sorted(
        {ch for word in corpus for ch in word if ch not in special_set}
    )

    id_to_token = list(special_tokens) + unique_chars
    token_to_id = {token: idx for idx, token in enumerate(id_to_token)}

    return {
        "token_to_id": token_to_id,
        "id_to_token": id_to_token,
    }

# Step 8 - encode_prompt
def encode_prompt(text, vocab, add_bos=True):
    """
    Note: a token is a char in this repo 

    token_to_id: Dict[char, int]
    id_to_token: List[char], where id maps to char 

    convert `text: str` to token ids  

    There are usually 2 parts to converting string to embeddings:
    1. tokenization (ie this encode_prompt func)
    2. embedding lookup: List[int] → `Tensor` of shape `(seq_len, dim)`
    each integer ID indexes into a learned matrix of shape `(vocab_size, dim)` 
    and pulls out a `dim`-dimensional vector.

    This function is only doing (1) 
    """

    token_to_id: Dict[str, int] = vocab["token_to_id"]
    id_to_token: List[str] = vocab['id_to_token']

    ids = [token_to_id["<bos>"]] if add_bos else [] 

    ids.extend([token_to_id.get(char, token_to_id["<unk>"]) for char in text]) 

    return ids

# Step 9 - decode_tokens
def decode_tokens(token_ids, vocab, skip_special=True):
    """
    Note: a token is a char in this repo 

    token_to_id: Dict[char, int]
    id_to_token: List[char], where id maps to char 

    convert `token_ids`: List[int] into original string: str
    
        (softmax)  (sample)   (decode_token)
    logits -> probs -> token_id -> string

    """

    id_to_token: List[str] = vocab['id_to_token']

    tokens = [] 
    if skip_special: 
        tokens = [
            token
            for token_id in token_ids
            if (token := id_to_token[token_id])[0] != "<"
        ]

    else:
        tokens = [id_to_token[token_id] for token_id in token_ids]

    return "".join(tokens)

# Step 10 - embed_tokens
import numpy as np

def embed_tokens(token_ids, embedding_matrix):
    """
    convert seq of token ids into token embedding (dense vector representation)
    
    this is the 1st operation in the transformer forward pass 
    
    Args:
        token_ids: list[int] of size T 
        embedding_matrix: matrix of shape V x D, where V is |vocab| size 

    Returns: 
        token embedding: T x D embedding vectors 
    """

    return embedding_matrix[token_ids]

# Step 11 - linear_projection
def linear_projection(x, weight, bias=None):
    """
    applies y = x @ weight + bias, with bias optional and broadcasting over leading axes.

    Given x of shape (..., D_in), a weight of shape (D_in, D_out), 
    and an optional bias of shape (D_out,), 

    return an array of shape (..., D_out) computing y = x @ weight + bias. 
    """
    y = x @ weight
    if bias is not None: 
        y += bias 

    return y

# Step 12 - init_kv_cache
import numpy as np

def init_kv_cache(max_seq_len, d_model):

    """
    allocates an empty contiguous KV cache for a single seq.

    Returns:
        Dictionary of K and V empty matrices of shape (max_seq_len, d_model)
        and 'length' key, which keep tracks of how many positions have been written so far 
    """
    return {
        "K": np.zeros((max_seq_len, d_model), dtype = np.float32),
        "V": np.zeros((max_seq_len, d_model), dtype = np.float32),
        "length": 0 
    }

# Step 13 - append_kv
import numpy as np

def append_kv(cache, k_new, v_new):
    """
    write new key and value rows into a contiguous KV cache

    Args:   
        cache: {
            "K": np.array((max_seq_len, d_model), dtype = np.float32),
            "V": np.array((max_seq_len, d_model), dtype = np.float32),
            "length": 0 
        }
        k_new, v_new: np.array of (t, d_model) shape 

    Returns:
        new_cache: same Dict format as `cache` arg
    """

    t, d_model = k_new.shape
    start = cache["length"]
    end = start + t

    max_len, cache_d_model = cache["K"].shape
    if end > max_len:
        raise ValueError(
            f"KV cache overflow: cannot append {t} rows starting at {start} "
            f"into cache of max length {max_len}."
        )

    cache["K"][start:end] = k_new
    cache["V"][start:end] = v_new
    cache["length"] = end
    return cache

# Step 14 - causal_attention
import numpy as np

def causal_attention(q, k, v, is_causal=True):
    """
    given query, key, and value matrices of shape (Tq, D) and (Tk, D), 
    compute scaled dot-product attention and return the attended output of shape (Tq, D). 

    when is_causal=True, 
    position i in the queries must not attend to keys at positions j > i + (Tk - Tq) 
    (so the standard causal mask applies when Tq == Tk, 
    and a single decode query Tq=1 attends to all Tk keys).

    Formula:
    softmax(qk^T / sqrt(dim)) * v 
    """

    tq, d_model = q.shape
    tk = k.shape[0]  # tk = tv 

    scores = q @ k.T / (d_model ** 0.5)
    
    if is_causal:
        # np.triu() is upper trinagle of an array, where True marks the disallowed (maskeed-out) future positions
        # hence, thee allowed attention pattern is lower triangular
        # k refers to the diagonal offset relative to the main diagonal k = 0 ,   
        mask = np.triu(np.ones((tq, tk), dtype = bool), k = tk - tq + 1)
        scores = np.where(mask, -np.inf, scores)
    
    return stable_softmax(scores) @ v

# Step 15 - model_prefill
def model_prefill(token_ids, params):
    """
    prefill pass of a tiny single-layer transformer. 
    1. embed the token_ids of shape (T,), 
    2. project them to Q, K, V with the weight matrices in params, 
    3. write the K and V rows into a freshly initialized KV cache, 
    4. run a single causal self-attention block, project the attention output with Wo, 
    5. project the LAST position's hidden state through W_out to return next-token logits. 
    
    The function returns (logits, cache) where logits has shape (V,) and cache is the populated KV cache dict.

    Wq, Wk, Wv should be d_model x d{k/q/v}
    """
    d_model = params['embedding'].shape[-1]

    embedding = embed_tokens(token_ids, params["embedding"]) # T x d_model

    q = linear_projection(embedding, params['Wq']) # (T, d_model) @ (d_model, dq) = (T, dq) 
    k = linear_projection(embedding, params['Wk'])
    v = linear_projection(embedding, params['Wv'])

    cache = init_kv_cache(params['max_seq_len'], d_model)
    cache = append_kv(cache, k, v)

    attention_score = causal_attention(q, k, v, True)
    hidden_state = linear_projection(attention_score, params["Wo"])

    logits = linear_projection(hidden_state[-1], params['W_out']) # (V,)

    return (logits.astype(np.float64), cache)

# Step 16 - model_decode_step
def model_decode_step(token_id: int, cache: dict, params: dict):
    """
    advance generation by one token using existing KV cache.

    1. embed the single incoming token_id
    2. project it to Q/K/V using the shared params
    3. update the cache in place with the new key/value row
    4. attend over every stored entry
    5. project the attention output to next-token logits

    The params dict carries the same keys used by model_prefill 
    (token embedding E, attention projections Wq/Wk/Wv/Wo, and output head W_out). 
    
    Return the logits vector of shape (V,) together with the updated cache.
    """

    embedding = embed_tokens([token_id], params['embedding'])

    q = linear_projection(embedding, params['Wq']) # (T, d_model) @ (d_model, dq) = (T, dq), but T = 1 here
    k = linear_projection(embedding, params['Wk'])
    v = linear_projection(embedding, params['Wv'])
    

    append_kv(cache, k, v)
    seq_len = cache["length"]
    attention_score = causal_attention(q, cache["K"][:seq_len], cache["V"][:seq_len], True)
    hidden_state = linear_projection(attention_score, params["Wo"])

    
    logits = linear_projection(hidden_state[-1], params['W_out']) # (V,)

    return (logits.astype(np.float64), cache)

# Step 17 - blocks_needed
def blocks_needed(num_tokens, block_size):
    """
    compute num fixed-size kv blocks required to store `num_tokens` 

    paged KV cache stores tokens in equally sized blocks

    if tokens dont fill the last block exactly, that partial block still counts (internal fragmentation) 

    return 0 when they are no tokens 
    """

    if num_tokens <= 0:
        return 0 
    
    num_blocks = num_tokens // block_size

    # check if last block is partial block 
    if num_tokens % block_size:
        num_blocks += 1

    return num_blocks

# Step 18 - init_block_allocator
def init_block_allocator(num_blocks, block_size, d_model):
    """
    set up paged KV cache allocator for use across many seqs 

    The allocator pre-allocates two global zeroed storage tensors (one for key, one for values) 
    shaped `(num_blocks, block_size, d_model)`, tracks a free list of block ids
    and keeps a per-sequence table mapping seq_id to the blocks it owns and how many tokens it currently holds

    Returns:
        dict of K_blocks, V_blocks, free_list, block_size, num_blocks, d_model, and seq_tables.
    """

    K = np.zeros((num_blocks, block_size, d_model))
    V = K.copy() 

    free_list = np.arange(num_blocks).tolist()

    seq_tables = {} 

    return {
        "K_blocks": K,
        "V_blocks": V,
        "free_list": free_list,
        "block_size": block_size,
        "num_blocks": num_blocks,
        "d_model": d_model,
        "seq_tables": seq_tables
    }

# Step 19 - allocate_block
def allocate_block(allocator, seq_id):
    """
    reserve one KV block for a sequence. 
    Pop a single block id from the allocator's free list, 
    append it to that sequence's block table 
    (creating an empty list entry if the sequence has never been seen), 
    and return the allocated block id. 

    If no free blocks remain,
    raise a RuntimeError with a clear out-of-memory message. 
    The allocator dict is mutated in place.
    """
    
    if not allocator["free_list"]:
        raise RuntimeError("OOM")

    free_block_id = allocator['free_list'].pop()    

    allocator['seq_tables'].setdefault(seq_id, []).append(free_block_id)

    return free_block_id

# Step 20 - free_block
def free_block(allocator, block_id):
    """
    return a single block id back to the allocator's free list by appending `block_id` 

    Thus, this makes block_id available again for future allocations. 
    The function should mutate the allocator in place and return None.
    """

    allocator['free_list'].append(block_id)

# Step 21 - append_to_paged_cache
def append_to_paged_cache(allocator, seq_id, k_new, v_new):
    """
    write the t new key/value rows into the sequence's paged blocks, 
    allocating fresh blocks from the free list when the current block table cannot hold the new positions. 

    the function must update the sequence's running length so later attention steps know how many valid slots exist. 

    k_new and v_new have shape (t, d_model) 
    and are written into consecutive logical positions starting just after the sequence's current length. 

    track the per-sequence length under allocator['seq_lengths'][seq_id] (initialize to 0 on first call).
    """
    block_size = allocator['block_size']
    
    t, d_model = k_new.shape

    seq_lengths = allocator.setdefault("seq_lengths", {})
    cur_len = seq_lengths.get(seq_id, 0)
    new_len = cur_len + t

    # only allocate blocks beyond what the sequence already holds
    # note that we can continue to use the last existing block (to reduce internal fragmentation) 
    existing_blocks = len(allocator["seq_tables"].get(seq_id, []))
    target_blocks = blocks_needed(new_len, block_size)
    for _ in range(max(0, target_blocks - existing_blocks)):
        allocate_block(allocator, seq_id)

    block_table = allocator["seq_tables"][seq_id]

    for i in range(t):
        logical_pos = cur_len + i
        tbl_idx = logical_pos // block_size
        slot_idx = logical_pos % block_size
        phys_block_id = block_table[tbl_idx]

        allocator["K_blocks"][phys_block_id, slot_idx] = k_new[i]
        allocator["V_blocks"][phys_block_id, slot_idx] = v_new[i]

    seq_lengths[seq_id] = new_len

# Step 22 - gather_kv_from_blocks
def gather_kv_from_blocks(allocator, seq_id):
    '''
    reconstructs a contiguous view of a sequence's keys and values from its paged blocks. 
    
    Use the sequence's block table 
    (
        allocator['seq_tables'][seq_id] 
        as a list of block ids plus its length in allocator['seq_lengths'][seq_id]
    ) 
    to copy out the valid rows from K_blocks and V_blocks into two (length, d_model) arrays. 
    
    Return the pair (K, V) as np.float32 arrays. 
    This is the bridge that lets attention treat a paged cache as if it were contiguous.
    '''

    block_ids = allocator['seq_tables'][seq_id] # list 

    seq_len = allocator['seq_lengths'].get(seq_id, 0)
    d_model = allocator['d_model']
    block_size = allocator["block_size"]
    
    K = np.zeros((seq_len, d_model), dtype=np.float32)
    V = np.zeros((seq_len, d_model), dtype=np.float32)

    remaining_seq_len = seq_len
    for pos in range(seq_len): 

        tbl_idx = pos // block_size 
        slot_idx = pos % block_size
        phys_block_id = block_ids[tbl_idx]
        
        K[pos] = allocator["K_blocks"][phys_block_id, slot_idx]
        V[pos] = allocator["V_blocks"][phys_block_id, slot_idx]
    
    return K, V

# Step 23 - paged_attention_step
def paged_attention_step(q, allocator, seq_id):
    '''
    Given a single-query row q of shape (1, d_model), the allocator, and a seq_id, 
    gather that sequence's keys and values from its blocks and run scaled-dot-product attention over them. 
    
    Treat the decode step as causal: the lone query token may attend to every cached key. 
    Return the attention output as a (1, d_model) array.
    '''

    K, V = gather_kv_from_blocks(allocator, seq_id)

    return causal_attention(q, K, V, True).astype(np.float64)

# Step 24 - free_sequence_blocks
def free_sequence_blocks(allocator, seq_id):
    '''
    release every block held by the given sequence back to the allocator's free pool 
    and then remove the sequence's entry from the allocator's seq table. 

    The function mutates the allocator in place and return None. 

    Use free_block to return each block id, 
    so the free-list bookkeeping stays consistent with the rest of the paged cache code.
    '''

    if seq_id not in allocator['seq_tables']:
        return 


    block_ids = allocator['seq_tables'][seq_id]

    for block_id in block_ids:
        free_block(allocator, block_id)
    
    allocator['seq_tables'].pop(seq_id)

    if 'seq_lengths' in allocator:
        if seq_id in allocator['seq_lengths']:
            allocator['seq_lengths'].pop(seq_id)

# Step 25 - kv_blocks_in_use
def kv_blocks_in_use(allocator):
    """
    report the current paged KV allocator occupancy. 

    Return a dict with keys 'used', 'free', and 'total', 
    where total is the allocator's configured block count, 
    free is the number of blocks still on the free list, and used is total minus free. 

    This is a small accounting helper used by the scheduler to decide whether new sequences can be admitted.
    """

    free = len(allocator['free_list'])
    seq_tables = allocator['seq_tables'] 
    used = 0 

    for seq_id, block_ids in seq_tables.items():
        used += len(block_ids)

    return {
        "used": used,
        "free": free, 
        "total": used + free 
    }

# Step 26 - make_request
def make_request(request_id: int, prompt_token_ids: list[int], max_new_tokens: int, sampling_params: dict):
    """
    packages a single inference request into a dictionary record. 
    The returned dict must carry the request id, 
    the prompt token ids (as a fresh list copy so later mutation of the caller's list does not leak in), 
    the max new tokens budget, 
    and the sampling parameters dict. 

    Keys must be exactly 'request_id', 'prompt_token_ids', 'max_new_tokens', and 'sampling_params'.
    """

    return {
        "request_id": request_id,
        "prompt_token_ids": prompt_token_ids.copy(),
        "max_new_tokens": max_new_tokens,
        "sampling_params": sampling_params
    }

# Step 27 - init_sequence_state
def init_sequence_state(request, params):
    """
    Bootstraps one inference sequence by running model prefill on the prompt 
    and packaging the resulting per-sequence state. 

    The returned dict must hold the request id, 
    the original prompt token ids, 
    an empty generated token list, 
    the KV cache produced by prefill, 
    the logits for the next-token decision, 
    a done flag, 
    and the sampling configuration. 

    Downstream decode helpers will read from this dict and mutate it in place each step.
    """

    logits, cache = model_prefill(request['prompt_token_ids'], params)

    state = {
        "request_id": request['request_id'],
        "prompt_token_ids": request['prompt_token_ids'].copy(),
        "max_new_tokens": request['max_new_tokens'],
        "sampling_params": request['sampling_params'].copy()
    }

    state['last_logits'] = logits
    state['cache'] = cache 
    state['done'] = False 
    state['generated'] = [] 

    return state

# Step 28 - sequence_decode_step
def sequence_decode_step(state, params, rng):
    """
    The sequence state dict has keys cache (KV cache), 
    last_logits (1D logits array for the next token), 
    generated (list of produced token ids), 
    request (carrying sampling_params), and status. 

    Your job is to pick the next token from last_logits according to the sampling params, 
    run one decode step to refresh the cache and logits, and append the new token to generated. 

    Sampling params may include greedy (bool), temperature (float), top_k (int), and top_p (float). 
    Return (next_token_id, state).
    """



    logits = state['last_logits']
    sampling_params = (
            state.get("sampling_params")
            or state.get("request", {}).get("sampling_params")
            or {}
        )

    greedy = sampling_params.get("greedy", False)
    temperature = sampling_params.get("temperature", None)
    top_k = sampling_params.get("top_k", None)
    top_p = sampling_params.get("top_p", None)

    if temperature:
        logits = apply_temperature(logits, temperature)

    if top_k: 
        logits = top_k_filter(logits, top_k)

    if top_p:
        probs = top_p_filter(logits, top_p)

    probs = stable_softmax(logits)

    if greedy:
        token_id = int(greedy_select(probs))
    else:
        token_id = int(sample_from_probs(probs, rng))

    next_logits, cache = model_decode_step(token_id, state['cache'], params)

    state['last_logits'] = next_logits 
    state['generated'].append(token_id)

    return (token_id, state)

# Step 29 - is_sequence_done
def is_sequence_done(state, eos_token_id):
    """
    Given a sequence state dict (with at least a generated list of token ids and a max_new_tokens budget) 
    and an EOS token id, return True if generation should stop, otherwise False. 

    Stop when the number of generated tokens has reached the budget, 
    or when the most recently generated token equals eos_token_id. 

    An empty generated list with a positive budget means the sequence has just started and is not done.
    """

    if state['max_new_tokens'] == 0:
        return True 

    return (len(state['generated']) == state['max_new_tokens']) or (
        bool(state['generated']) and state['generated'][-1] == eos_token_id
    )

# Step 30 - generate_single_sequence
def generate_single_sequence(request, params, eos_token_id, rng):
    '''
    drive end-to-end generation for one request: 
    1. initialize the per-sequence state from the prompt
    2. then keep producing tokens until the sequence is finished (EOS or the per-request budget is hit),
    3. and finally return the list of generated token ids (the prompt tokens are NOT included).

    Helpers used: init_sequence_state, sequence_decode_step, and is_sequence_done
    The returned value is a plain list[int] of the newly generated ids in the order they were produced.
    '''

    state = init_sequence_state(request, params)
    token_ids = [] 

    while not is_sequence_done(state, eos_token_id):
        token_id, state = sequence_decode_step(state, params, rng)
        token_ids.append(token_id)

    return token_ids

# Step 31 - build_batch_step_input
import numpy as np

def build_batch_step_input(sequences):
    '''
    Given a list of sequence-state dicts (each with token_ids list, a done flag, and request_id), 
    collect the next input token id for every sequence that is still active. 

    Return a dict with active_indices (positions of active sequences in the original list, in order) 
    and input_ids (an int64 NumPy array of shape (B,) holding the last token id of each active sequence).
    '''
    active_indices = [] 
    input_ids = [] 
    for i, seq in enumerate(sequences):
        
        if seq['done']: 
            continue 
            
        last_token_id = seq['token_ids'][-1] 
        
        active_indices.append(i)
        input_ids.append(last_token_id)


    return {
        "active_indices": active_indices,
        "input_ids": np.array(input_ids, dtype = np.int64) 
    }

# Step 32 - batched_decode_step
def batched_decode_step(params, sequences, sampling_config):
    '''
    advances every active sequence in a batch by exactly one token in lockstep. 

    For each sequence whose done flag is False, 
    run a single decode forward pass on its own KV cache, 
    turn the returned logits into a sampled (or greedy) next token, 
    and append that token to seq['token_ids']. 

    Sequences already marked done must be left untouched. 
    The function mutates sequences in place and also returns it.
    '''

    batch = build_batch_step_input(sequences)

    greedy = sampling_config.get("greedy", False)
    temperature = sampling_config.get("temperature", None)
    top_k = sampling_config.get("top_k", None)
    top_p = sampling_config.get("top_p", None)
    rng = sampling_config.get('rng', None)

    for i, active_idx in enumerate(batch['active_indices']):

        input_id = batch['input_ids'][i]
        
        logits, cache = model_decode_step(input_id, sequences[active_idx]['kv_cache'], params)

        if temperature:
            logits = apply_temperature(logits, temperature)

        if top_k: 
            logits = top_k_filter(logits, top_k)

        if top_p:
            probs = top_p_filter(logits, top_p)

        probs = stable_softmax(logits)

        if greedy:
            token_id = int(greedy_select(probs))
        else:
            token_id = int(sample_from_probs(probs, rng))

        sequences[active_idx]['token_ids'].append(token_id)

    return sequences

# Step 33 - static_batch_generate
def static_batch_generate(params, requests, sampling_config, max_new_tokens):
    '''
    drive end-to-end generation across a batch of requests with synchronized decode steps. 
    
    For each request,
    run prefill to build its KV cache and obtain the first set of logits,
    then repeatedly sample 
    and feed back the next token for every still-active sequence until each one hits its per-request budget 
    or the global max_new_tokens cap. 
    
    Return one record per request with the request id 
    and the list of generated token ids (the prompt is NOT included in the output).
    '''
    states = [None] * len(requests)
    for i, req in enumerate(requests):
        state = init_sequence_state(req, params)
        states[i] = state 

    greedy = sampling_config.get("greedy", False)
    temperature = sampling_config.get("temperature", None)
    top_k = sampling_config.get("top_k", None)
    top_p = sampling_config.get("top_p", None)
    rng = sampling_config.get('rng', None)

    while True:
        is_all_seq_done = True 

        for i, state in enumerate(states):
            if state['done']: 
                continue 

            if len(state['generated']) == min(max_new_tokens, state['max_new_tokens']):
                state['done'] = True 
                continue 

            if state['generated']: 
                last_token_id = state['generated'][-1] 
                logits, cache = model_decode_step(last_token_id, state['cache'], params)
            
            else: 
                logits = state['last_logits']

            if temperature:
                logits = apply_temperature(logits, temperature)

            if top_k: 
                logits = top_k_filter(logits, top_k)

            if top_p:
                probs = top_p_filter(logits, top_p)

            probs = stable_softmax(logits)

            if greedy:
                token_id = int(greedy_select(probs))
            else:
                token_id = int(sample_from_probs(probs, rng))

            state['generated'].append(token_id)
            
            is_all_seq_done = False

        if is_all_seq_done:
            break 
    
    return [
        {
            "request_id": state['request_id'],
            "output_ids": state['generated']
        }
        for state in states 
    ]

# Step 34 - has_free_capacity
def has_free_capacity(allocator, required_blocks):
    '''
    return True only when the number of free blocks is at least required_blocks
    Else, return False
    '''
    return required_blocks <= len(allocator['free_list'])

# Step 35 - continuous_batch_step
def continuous_batch_step(params, running, allocator, sampling_config):
    """
    Advances every active sequence in `running` by one decoded token using the paged allocator.
    
    Each sequence carries its own block table inside the shared paged allocator, 
    so the step must project Q/K/V for the sequence's last input token, 
    write into its paged cache, attend, sample with the shared sampling_config, 
    and append the new token to that sequence's records. 
    
    Sequences already marked done are skipped, 
    and a sequence becomes done when it hits its max_new_tokens budget or emits eos_token_id. 
    
    The function mutates running and allocator in place and returns the updated running list.
    """
    greedy = sampling_config.get("greedy", False)
    temperature = sampling_config.get("temperature", None)
    top_k = sampling_config.get("top_k", None)
    top_p = sampling_config.get("top_p", None)
    rng = sampling_config.get("rng", None)
    default_eos = sampling_config.get("eos_token_id", None)

    for seq in running:
        if seq.get("done", False):
            continue

        if "token_ids" in seq and seq["token_ids"]:
            last_token_id = int(seq["token_ids"][-1])
        else:
            prompt_ids = seq.get("prompt_token_ids", [])
            gen_ids = seq.get("generated", [])
            last_token_id = int((list(prompt_ids) + list(gen_ids))[-1])

        seq_id = seq["request_id"]

        embedding = embed_tokens([last_token_id], params["embedding"])
        q = linear_projection(embedding, params["Wq"])
        k = linear_projection(embedding, params["Wk"])
        v = linear_projection(embedding, params["Wv"])

        append_to_paged_cache(allocator, seq_id, k, v)

        k_cached, v_cached = gather_kv_from_blocks(allocator, seq_id)
        attn_out = causal_attention(q, k_cached, v_cached, is_causal=True)
        hidden = linear_projection(attn_out, params["Wo"])
        logits = linear_projection(hidden[-1], params["W_out"]).astype(np.float64)

        if temperature:
            logits = apply_temperature(logits, temperature)

        if top_k:
            logits = top_k_filter(logits, top_k)

        if top_p:
            logits = top_p_filter(logits, top_p)

        probs = stable_softmax(logits)

        if greedy:
            token_id = int(greedy_select(probs))
        else:
            token_id = int(sample_from_probs(probs, rng))

        token_ids = seq.setdefault("token_ids", [])
        token_ids.append(token_id)

        generated = seq.setdefault("generated", [])
        generated.append(token_id)

        seq["length"] = len(token_ids)

        eos_token_id = seq.get("eos_token_id", default_eos)
        if "max_new_tokens" in seq and is_sequence_done(seq, eos_token_id):
            seq["done"] = True

    return running

# Step 36 - run_continuous_batching
def run_continuous_batching(params, requests, allocator, sampling_config, max_steps):
    '''
    drive the full continuous-batching generation loop

    Given a list of pending requests and a paged allocator, 
    the function should keep a running batch of in-flight sequences, 
    advance them one synchronized decode step at a time, 
    retire any sequence that hits EOS or its max_new_tokens budget, 
    and return a list of completion dicts (one per finished request) 
    with keys 'request_id' and 'output_ids'. 
    
    Sequences should be admitted from the waiting list whenever there is room, 
    and the loop must terminate when either everyone is done or max_steps decode iterations have elapsed.
    '''

    waiting = list(requests)
    running = []
    completed = []
    default_eos = sampling_config.get("eos_token_id", None)

    for _ in range(max_steps):
        still_waiting = []
        for req in waiting:
            prompt_ids = list(req["prompt_token_ids"])
            if blocks_needed(len(prompt_ids), allocator["block_size"]) > kv_blocks_in_use(allocator)["free"]:
                still_waiting.append(req)
                continue

            if prompt_ids:
                emb = embed_tokens(prompt_ids, params["embedding"])
                k = linear_projection(emb, params["Wk"])
                v = linear_projection(emb, params["Wv"])
                append_to_paged_cache(allocator, req["request_id"], k, v)

            running.append({
                "request_id": req["request_id"],
                "token_ids": prompt_ids,
                "generated": [],
                "length": len(prompt_ids),
                "done": False,
                "max_new_tokens": req["max_new_tokens"],
                "eos_token_id": req.get("eos_token_id", default_eos),
            })
        waiting = still_waiting

        if not running and not waiting:
            break

        if running:
            continuous_batch_step(params, running, allocator, sampling_config)

            still_running = []
            for seq in running:
                if is_sequence_done(seq, seq.get("eos_token_id", default_eos)):
                    completed.append({"request_id": seq["request_id"], "output_ids": list(seq["generated"])})
                    free_sequence_blocks(allocator, seq["request_id"])
                else:
                    still_running.append(seq)
            running = still_running

        if not running and not waiting:
            break

    for seq in running:
        completed.append({"request_id": seq["request_id"], "output_ids": list(seq["generated"])})
        free_sequence_blocks(allocator, seq["request_id"])

    return completed

# Step 37 - priority_queue_push
import heapq

def priority_queue_push(heap, priority, request):
    '''
    insert a request onto a min-heap priority queue keyed by priority (smaller value = higher priority). 
    Each heap entry is a tuple (priority, counter, request) 
    where counter provides a stable, deterministic tie-breaker 
    so two requests with the same priority preserve their insertion order.
    '''
    heapq.heappush(heap, (priority, len(heap), request))
    return heap

# Step 38 - priority_queue_pop
import heapq

def priority_queue_pop(heap):
    '''
    remove and return the request with the smallest priority value from a min-heap built with priority_queue_push
    The heap stores tuples of the form (priority, counter, request). 
    If the heap is empty, return None. Only the request payload is returned, not the priority or counter.
    '''

    if not heap:
        return None 

    priority, counter, req = heapq.heappop(heap)

    return req

# Step 39 - select_admissions
def select_admissions(waiting_heap, allocator, block_size, max_admit):
    '''
    Walk the waiting priority queue 
    and admit as many high-priority requests as the paged allocator can currently host, 
    up to max_admit
    '''
    if block_size is None:
        block_size = allocator.get("block_size", 1)

    free_blocks = len(allocator["free_list"])
    admitted = []

    while waiting_heap:
        if max_admit is not None and len(admitted) >= max_admit:
            break

        req = priority_queue_pop(waiting_heap)
        if req is None:
            break

        prompt_ids = req.get("prompt_ids") or req.get("prompt_token_ids") or []
        needed = blocks_needed(len(prompt_ids), block_size)

        if needed <= free_blocks:
            admitted.append(req)
            free_blocks -= needed
        else:
            priority_queue_push(waiting_heap, req.get("priority", 0), req)
            break

    return admitted

# Step 40 - preempt_sequence
def preempt_sequence(sequence, allocator, waiting_heap):
    """
    Evict a running sequence, free its paged KV blocks, re-enqueue a rebuilt
    request onto `waiting_heap` at its original priority, and return the request.

    The function should release every paged block held by the sequence back to the allocator 
    and re-enqueue the sequence's request onto the waiting priority queue at its original priority, 
    so the scheduler can resume it later. 
    
    Return the request dict that was pushed back. 
    The sequence dict carries the keys request_id, token_ids, block_ids, prompt_ids, max_new_tokens, and priority; 
    rebuild the request record from these fields. Both allocator and waiting_heap are mutated in place.
    """
    seq = sequence
    seq_id = seq["request_id"]
    priority = seq.get("priority", 0)

    if (
        seq.get("block_ids")
        and isinstance(allocator, dict)
        and "seq_tables" in allocator
        and seq_id not in allocator["seq_tables"]
    ):
        allocator["seq_tables"][seq_id] = list(seq["block_ids"])

    free_sequence_blocks(allocator, seq_id)

    raw_prompt = (
        seq.get("prompt_token_ids")
        if seq.get("prompt_token_ids") is not None
        else seq.get("prompt_ids", [])
    )
    prompt_tokens = list(raw_prompt)

    request = {
        "request_id": seq_id,
        "prompt_token_ids": prompt_tokens,
        "prompt_ids": list(prompt_tokens),
        "max_new_tokens": seq["max_new_tokens"],
        "priority": priority,
    }

    priority_queue_push(waiting_heap, priority, request)
    return request

# Step 41 - schedule_step
def schedule_step(waiting_heap, running, allocator, block_size, max_running):
    '''
    Given the current running batch and a waiting priority queue, 
    enforce the max_running cap by preempting excess sequences, 
    then admit as many waiting requests as the paged allocator can fit. 

    Return a dict with the updated running list and the list of newly admitted requests that still need prefi
    '''
    evicted = [] 

    while len(running) > max_running:
        evicted_seq = running.pop(-1)
        evicted_req = preempt_sequence(evicted_seq, allocator, waiting_heap) 

        evicted.append(evicted_req)

    max_admit = max(0, max_running - len(running)) 
    admitted = select_admissions(waiting_heap, allocator, block_size, max_admit) 

    return {
        'running': running,
        'newly_admitted': admitted
    }

# Step 42 - format_stream_chunk
def format_stream_chunk(request_id, token_id, token_text, finished):
    """
    packages a single streaming token event into a chunk dict that the serving API yields back to clients. 
    The returned dict must contain exactly the keys 'request_id', 'token_id', 'text', and 'finished', 
    in that order, holding the corresponding inputs. 

    This is the unit of output that a streaming endpoint emits once per generated token.
    """

    return {
        "request_id": request_id,
        'token_id': token_id,
        'text': token_text,
        'finished': finished
    }

# Step 43 - submit_request
def submit_request(server_state, prompt, max_new_tokens, priority, vocab):
    '''
    adds a new generation request to a running mini-LLM server. 

    The function must encode the prompt, 
    build a request record, 
    and enqueue it in the waiting priority queue, 
    while also assigning and returning a fresh string request id (e.g. 'req-0', 'req-1', ...). 

    The integer counter at server_state['next_request_id'] must be bumped so subsequent calls get unique ids. 
    The request is pushed with the given numeric priority; 
    smaller priority values will be popped first by the scheduler.
    '''

    encoding = encode_prompt(prompt, vocab)
    req_id = f"req-{server_state['next_request_id']}"

    server_state['next_request_id'] += 1 
    req = make_request(req_id, encoding, max_new_tokens, {})
    priority_queue_push(server_state['waiting_heap'], priority, req)

    return req_id

# Step 44 - drive_until_complete
def drive_until_complete(server_state, params, allocator, sampling_config, vocab, max_steps):
    '''
    the server's main driver loop. 

    Repeatedly admit waiting requests, 
    decode the running batch, 
    emit a stream chunk for every newly generated token, 
    retire finished sequences (freeing their KV blocks),
    and stop when the queues are drained or max_steps is reached.

    Mutate server_state in place and return the list of new stream chunks produced during this call
    do not return the server-state dictionary. 
    An empty run (max_steps == 0, or nothing waiting/running) returns [].

    server_state uses these keys (create any that are missing, leave any extra keys untouched):
    waiting_heap: priority heap of pending request records (the same shape submit_request pushes)
    running: list of in-flight sequence dicts
    completed: dict mapping request_id to {request_id, output_ids, chunks, finish_reason}
    streams: dict mapping request_id to the ordered list of chunks so far
    max_running (optional, default 4): concurrency cap
    eos_token_id (optional): stop token; fall back to sampling_config['eos_token_id'], then -1
    The paged allocator is the separate allocator argument and already carries block_size and the free list. 
    Do not require block_size on server_state. 
    Each returned chunk must match format_stream_chunk: keys request_id, token_id, text, and finished.
    '''
    waiting_heap = server_state.setdefault("waiting_heap", [])
    running = server_state.setdefault("running", [])
    completed = server_state.setdefault("completed", {})
    streams = server_state.setdefault("streams", {})
    max_running = server_state.get("max_running", 4)

    eos_token_id = server_state.get("eos_token_id")
    if eos_token_id is None:
        eos_token_id = (sampling_config or {}).get("eos_token_id", -1)
    if eos_token_id is None:
        eos_token_id = -1

    new_chunks = []
    if max_steps <= 0:
        return new_chunks

    def retire(seq, reason):
        rid = seq["request_id"]
        completed[rid] = {
            "request_id": rid,
            "output_ids": list(seq["generated"]),
            "chunks": streams.setdefault(rid, []),
            "finish_reason": reason,
        }
        free_sequence_blocks(allocator, rid)

    for _ in range(max_steps):
        # 1) admit waiting requests (highest priority first, stop at first that doesn't fit)
        while waiting_heap and len(running) < max_running:
            req = waiting_heap[0][2]
            prompt_ids = list(req["prompt_token_ids"])
            if blocks_needed(len(prompt_ids), allocator["block_size"]) > len(allocator.get("free_list", [])):
                break
            heapq.heappop(waiting_heap)

            rid = req["request_id"]
            streams.setdefault(rid, [])
            seq = {
                "request_id": rid,
                "token_ids": prompt_ids,
                "generated": [],
                "length": len(prompt_ids),
                "done": False,
                "max_new_tokens": req["max_new_tokens"],
                "eos_token_id": eos_token_id,
            }

            if req["max_new_tokens"] <= 0 or not prompt_ids:
                seq["done"] = True
                retire(seq, "length")
                continue

            # prefill: write the prompt's K/V into the paged cache (same as step 36)
            emb = embed_tokens(prompt_ids, params["embedding"])
            append_to_paged_cache(allocator, rid,
                                  linear_projection(emb, params["Wk"]),
                                  linear_projection(emb, params["Wv"]))
            running.append(seq)
            
        # 2) decode one step
        active = [s for s in running if not s["done"]]
        continuous_batch_step(params, running, allocator, sampling_config)

        # 3) stream chunks
        for seq in active:
            tok = seq["generated"][-1]
            done = bool(seq["done"]) or is_sequence_done(seq, eos_token_id)
            seq["done"] = done
            chunk = format_stream_chunk(seq["request_id"], tok,
                                        decode_tokens([tok], vocab), done)
            streams[seq["request_id"]].append(chunk)
            new_chunks.append(chunk)

        # 4) retire finished, free KV blocks
        still_running = []
        for seq in running:
            if seq["done"]:
                hit_eos = bool(seq["generated"]) and seq["generated"][-1] == eos_token_id
                retire(seq, "eos" if hit_eos else "length")
            else:
                still_running.append(seq)
        running[:] = still_running

        if not running and not waiting_heap:
            break

    return new_chunks

# Step 45 - collect_request_output
def collect_request_output(server_state, request_id):
    """
    Fetch the finished generation record for `request_id` from server_state['completed'].
    Returns {'request_id', 'output_ids', 'chunks'} or None if there is no completed record.
    """
    record = server_state.get("completed", {}).get(request_id)
    if record is None:
        return None

    return {
        "request_id": request_id,
        "output_ids": list(record.get("output_ids", [])),
        "chunks": list(record.get("chunks", [])),
    }

# Step 46 - build_completion_response
def build_completion_response(server_state, request_id, vocab):
    """
    Assemble the final completion payload for a finished request, or None if not completed.

    Look up the completed record, decode its output token ids into a string, 
    and return a response dict with keys 'request_id', 'text', 'output_ids', and 'finish_reason'
    """
    output = collect_request_output(server_state, request_id)
    if output is None:
        return None

    # collect_request_output omits finish_reason, so read it from the raw record
    record = server_state.get("completed", {}).get(request_id, {})

    return {
        "request_id": request_id,
        "text": decode_tokens(output["output_ids"], vocab),
        "output_ids": output["output_ids"],
        "finish_reason": record.get("finish_reason", "stop"),
    }

# Step 47 - time_to_first_token
def time_to_first_token(events: list[dict]):
    '''
 
    Each event is a dict with keys request_id, event (one of 'submit', 'token', 'finish'), and time (float seconds)

    return ttft for each request_id 
    '''
    reqs = {}
    ttfts = {} 
    for event in events:
        if event['event'] == "submit":
            reqs[event['request_id']] = event['time']
        
        elif event['event'] == 'token':
            time_from_start = event['time'] - reqs[event['request_id']]

            if event['request_id'] not in ttfts:
                ttfts[event['request_id']] = time_from_start
            else:
                ttfts[event['request_id']] = min(ttfts[event['request_id']], time_from_start) 
    
    return ttfts

# Step 48 - inter_token_latency
def inter_token_latency(events):
    """
    Mean gap between consecutive 'token' events, per request_id.
    Timestamps are sorted per request, so out-of-order logs are handled.
    Requests with fewer than two token events map to 0.0.
    """
    token_times_by_request = {} # req_id -> [] of times 

    for event in events:
        if event["event"] != "token":
            continue
        token_times_by_request.setdefault(event["request_id"], []).append(event["time"])

    mean_latency_by_request = {}
    for request_id, token_times in token_times_by_request.items():
        sorted_times = sorted(token_times)

        if len(sorted_times) < 2:
            mean_latency_by_request[request_id] = 0.0
            continue

        total_gap = 0
        for i in range(1, len(sorted_times)):
            total_gap += sorted_times[i] - sorted_times[i - 1]

        num_gaps = len(sorted_times) - 1
        mean_latency_by_request[request_id] = total_gap / num_gaps

    return mean_latency_by_request

# Step 49 - aggregate_throughput
def aggregate_throughput(events, total_time):
    """
    Overall throughput for a benchmark run.
    Tokens = events of type 'token' or 'first_token'; requests = events of type 'finish'.
    """
    total_tokens = 0
    total_requests = 0

    for event in events:
        event_type = event["type"]

        if event_type == "token" or event_type == "first_token":
            total_tokens += 1
        elif event_type == "finish":
            total_requests += 1

    return {
        "tokens_per_second": total_tokens / total_time,
        "requests_per_second": total_requests / total_time,
        "total_tokens": total_tokens,
        "total_requests": total_requests,
    }

# Step 50 - latency_percentiles
def latency_percentiles(latencies, percentiles):
    """
    Map each requested percentile (0-100) to its latency value (linear interpolation).
    Empty input returns 0.0 for every requested percentile.
    """
    if len(latencies) == 0:
        return {float(percentile): 0.0 for percentile in percentiles}

    latency_array = np.asarray(latencies, dtype=np.float64)

    percentile_to_latency = {}
    for percentile in percentiles:
        percentile_to_latency[float(percentile)] = float(np.percentile(latency_array, percentile))

    return percentile_to_latency

# Step 51 - run_throughput_latency_benchmark
def run_throughput_latency_benchmark(params, allocator, vocab, prompts, sampling_config, max_new_tokens, max_steps):
    """
    Top-level benchmark harness: submit every prompt, drive the server one step at a time,
    timestamp every emitted chunk, and aggregate TTFT / ITL / throughput / percentiles.
    """
    server_state = {
        "waiting_heap": [],
        "running": [],
        "next_request_id": 0,
        "completed": {},
        "streams": {},
    }
    events = []
    tick = 0  # logical clock: all submits happen at tick 0, decode step n happens at tick n

    # 1) submit every prompt at priority 0, logging a submit event for each
    for prompt in prompts:
        request_id = submit_request(server_state, prompt, max_new_tokens, 0, vocab)
        events.append({
            "request_id": request_id,
            "event": "submit",
            "type": "submit",
            "time": float(tick),
        })

    # 2) drive one decode step at a time so every chunk gets its own timestamp
    seen_first_token = set()
    for _ in range(max_steps):
        step_chunks = drive_until_complete(
            server_state, params, allocator, sampling_config, vocab, max_steps=1
        )
        tick += 1

        for chunk in step_chunks:
            request_id = chunk["request_id"]

            if request_id in seen_first_token:
                token_type = "token"
            else:
                token_type = "first_token"
                seen_first_token.add(request_id)

            events.append({
                "request_id": request_id,
                "event": "token",
                "type": token_type,
                "time": float(tick),
            })

            if chunk["finished"]:
                events.append({
                    "request_id": request_id,
                    "event": "finish",
                    "type": "finish",
                    "time": float(tick),
                })

        nothing_left = not server_state["running"] and not server_state["waiting_heap"]
        stuck = not step_chunks and not server_state["running"]
        if nothing_left or stuck:
            break

    total_time = float(max(tick, 1))  # must be positive for the throughput division

    # 3) aggregate metrics
    ttft_by_request = time_to_first_token(events)
    percentiles = sampling_config.get("percentiles", [50, 90, 99])

    return {
        "ttft": ttft_by_request,
        "itl": inter_token_latency(events),
        "throughput": aggregate_throughput(events, total_time),
        "percentiles": latency_percentiles(list(ttft_by_request.values()), percentiles),
        "total_time": total_time,
    }

