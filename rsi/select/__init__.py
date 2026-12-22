"""Experience selection (docs/PLAN.md §4.6):

    S = w_a*align + w_n*novelty + w_b*brevity - w_r*redundancy - w_h*harm

`grad_align` computes align / harm from per-example gradients (needs torch and a
GPU; the math is in pure functions), `redundancy` holds the torch-free novelty,
brevity and greedy redundancy code, `scorer` combines them under a GPU-seconds
budget. Everything imports without torch.
"""
