"""
Build a Mini LLM Inference Server

Assembled from your step-by-step solutions.
"""

import numpy as np

# Step 1 - stable_softmax
import torch 
import numpy as np
def stable_softmax(logits):
    # TODO: compute a numerically stable softmax over the last axis of logits.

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
    # TODO: scale logits by 1 / temperature; if temperature <= 0, return logits unchanged (greedy).
    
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
    # TODO: keep only the k largest logits along the last axis, set the rest to -inf
    
    if k >= logits.shape[-1]:
        return logits.copy()

    threshold = np.partition(logits, -k, axis=-1)[..., -k]

    return np.where(logits >= np.expand_dims(threshold, axis=-1),
                    logits,
                    -np.inf)

