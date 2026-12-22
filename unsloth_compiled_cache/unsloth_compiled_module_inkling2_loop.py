"""
2026.12.2
2026.12.3
5.25.1
1.15.0
__UNSLOTH_VERSIONING__
"""

# Unsloth auto generated code
# Copyright 2023-present Daniel Han-Chen, Michael Han-Chen & the Unsloth team. All rights reserved.
#
# This program is free software: you can redistribute it and/or modify
# it under the terms of the GNU Lesser General Public License as published by
# the Free Software Foundation, either version 3 of the License, or
# (at your option) any later version.
#
# This program is distributed in the hope that it will be useful,
# but WITHOUT ANY WARRANTY; without even the implied warranty of
# MERCHANTABILITY or FITNESS FOR A PARTICULAR PURPOSE.  See the
# GNU General Public License for more details.
#
# You should have received a copy of the GNU Lesser General Public License
# along with this program.  If not, see <https://www.gnu.org/licenses/>.


import os
import sys
import torch
import importlib.util
import math
if importlib.util.find_spec("unsloth_studio") is None:
    UNSLOTH_STUDIO_ENABLED = False
else:
    UNSLOTH_STUDIO_ENABLED = os.environ.get("UNSLOTH_STUDIO_DISABLED", "0") == "0"
pass
from typing import Any, List, Optional, Tuple, Union, Dict, Set, Callable
import math

UNSLOTH_ENABLE_LOGGING = os.environ.get("UNSLOTH_ENABLE_LOGGING", "0") == "1"
UNSLOTH_ENABLE_CCE = os.environ.get("UNSLOTH_ENABLE_CCE", "1") == "1"
UNSLOTH_COMPILE_DISABLE = os.environ.get("UNSLOTH_COMPILE_DISABLE", "0") in ("1", "partial",)
UNSLOTH_COMPILE_LOCATION = os.environ.get("UNSLOTH_COMPILE_LOCATION", "unsloth_compiled_cache")
if UNSLOTH_COMPILE_LOCATION not in sys.path:
    sys.path.insert(0, UNSLOTH_COMPILE_LOCATION)

import logging
logger_compiler = logging.getLogger(__name__)
if UNSLOTH_ENABLE_LOGGING:
    logger_compiler.setLevel(logging.DEBUG)

# Kept for code that reads it; the count itself is UNSLOTH_INFERENCE_RUNS, shared by every generated module.
global INFERENCE_RUNS
INFERENCE_RUNS = 0

try:
    import torch._dynamo.eval_frame as torch_dynamo_eval_frame
    torch_dynamo_eval_frame._stance.stance
    torch_compiler_set_stance = torch.compiler.set_stance
except:
    torch_dynamo_eval_frame = None
    torch_compiler_set_stance = None
pass

# The stance is process wide, so whether Unsloth owns it lives in unsloth_zoo, shared by
# every generated module: inference in one model's module, training in another's.
from unsloth_zoo.temporary_patches.utils import UNSLOTH_EAGER_STANCE_OWNED, unsloth_claim_eager_stance, unsloth_owns_stance, unsloth_release_stance
from unsloth_zoo.temporary_patches.utils import UNSLOTH_INFERENCE_RUNS, unsloth_reset_inference_runs

def unsloth_training_stance():
    # eager_on_recompile is global: left on by generate() or eval forwards, every recompile
    # in a later training step (new sequence length, model.train() without for_training)
    # would silently run the eager body. Training forwards restore the default stance,
    # unless the user chose eager_on_recompile themselves. Every set_stance call installs a
    # fresh stance object, so ours is still active only if the current one `is` it; a user
    # set_stance since then (even to eager_on_recompile again) is theirs and stays.
    UNSLOTH_INFERENCE_RUNS[0] = 0
    if len(UNSLOTH_EAGER_STANCE_OWNED) != 0 and torch_dynamo_eval_frame is not None:
        current = torch_dynamo_eval_frame._stance
        # Ownership is only dropped once ours is reset: a temporary stance scope's exit restores
        # one of our exact objects, which a later training forward must still recognise.
        if current.stance == "eager_on_recompile" and unsloth_owns_stance(current):
            # Only the reset object: an outer scope may still restore another one of ours.
            # Put back what the caller had before Unsloth switched (force_eager, a backend, ...).
            previous = unsloth_release_stance(current)
            if previous is not None and hasattr(torch_dynamo_eval_frame, "_set_stance"):
                torch_dynamo_eval_frame._set_stance(previous)
            else:
                torch_compiler_set_stance(stance = "default", skip_guard_eval_unsafe = False)
pass

from unsloth_zoo import DEVICE_TYPE_TORCH, DEVICE_COUNT
from unsloth_zoo.temporary_patches.utils import UNSLOTH_DECODE_COMPILE


from unsloth_zoo.loss_utils import (
    HAS_CUT_CROSS_ENTROPY,
    fused_linear_cross_entropy,
    unsloth_fused_ce_loss,
)
from unsloth_zoo.fused_losses.forward_adapter import lm_head_fake_quantize, lm_head_needs_module_forward, lm_head_weight_meta, unsloth_fused_lm_head_loss
from unsloth_zoo.fused_losses.forward_install import _can_fuse_loss, _fuses_model
from unsloth_zoo.compiler import lm_head_on_old_cuda_arch
from unsloth_zoo.fused_losses.cross_entropy_loss import unsloth_count_aware_cross_entropy, unsloth_loss_count_kwargs, unsloth_fsdp_unshard
from unsloth_zoo.fused_losses.aux_loss import unsloth_ga_scale_aux_loss

scaled_dot_product_attention = torch.nn.functional.scaled_dot_product_attention
@torch.compiler.disable(recursive = False)
def disable_compile_scaled_dot_product_attention(*args, **kwargs):
    return scaled_dot_product_attention(*args, **kwargs)
pass


from transformers.modeling_flash_attention_utils import is_flash_attn_available

if is_flash_attn_available():
    try:
        from transformers.modeling_flash_attention_utils import flash_attn_supports_top_left_mask
    except:
        flash_attn_supports_top_left_mask = None
    try:
        from transformers.modeling_flash_attention_utils import _flash_attention_forward
    except:
        _flash_attention_forward = None
    try:
        from transformers.modeling_flash_attention_utils import FlashAttentionKwargs
    except:
        FlashAttentionKwargs = None
    try:
        from transformers.modeling_flash_attention_utils import flash_attn_varlen_func
    except:
        flash_attn_varlen_func = None
else:
    flash_attn_supports_top_left_mask = None
    _flash_attention_forward = None
    FlashAttentionKwargs = None
    flash_attn_varlen_func = None
pass


torch_compile_options = {'epilogue_fusion': True, 'max_autotune': False, 'shape_padding': True, 'trace.enabled': False, 'triton.cudagraphs': False, 'debug': False, 'dce': True, 'memory_planning': True, 'coordinate_descent_tuning': False, 'trace.graph_diagram': False, 'compile_threads': 32, 'disable_progress': True, 'verbose_progress': False, 'triton.multi_kernel': 0, 'triton.use_block_ptr': False, 'triton.enable_persistent_tma_matmul': False, 'triton.autotune_at_compile_time': False, 'triton.cooperative_reductions': False, 'combo_kernels': True, 'benchmark_combo_kernel': True, 'combo_kernel_foreach_dynamic_shapes': True, 'triton.mix_order_reduction': False}

from torch.nn import CrossEntropyLoss
from unsloth_zoo.temporary_patches.utils import torch_compile_with_fallback

@torch_compile_with_fallback(fullgraph = True, dynamic = True, options = torch_compile_options)
def normal_cross_entropy_loss(self, hidden_states, labels):
    logits = self.lm_head(hidden_states)
    logits = logits.float()
    # Shift so that tokens < n predict n
    shift_logits = logits[..., :-1, :].contiguous()
    shift_labels = labels[..., 1:].contiguous()
    # Flatten the tokens
    loss_fct = CrossEntropyLoss()
    shift_logits = shift_logits.view(-1, self.config.vocab_size)
    shift_labels = shift_labels.view(-1)
    # Enable model parallelism
    shift_labels = shift_labels.to(shift_logits.device)
    loss = loss_fct(shift_logits, shift_labels)
    return loss, logits
pass

# We need an empty logits flag to warn people logits will not be returned anymore unless asked ie
# os.environ['UNSLOTH_RETURN_LOGITS'] = '1'
LOGITS_ERROR_STRING = \
    "Unsloth: Logits are empty from 2024.11 onwards. To get raw logits again, please "\
    'set the environment variable `UNSLOTH_RETURN_LOGITS` to `"1" BEFORE starting to train ie before `trainer.train()`. For example:\n'\
    "```\nimport os\n"\
    "os.environ['UNSLOTH_RETURN_LOGITS'] = '1'\n"\
    "trainer.train()\n```\n"\
    "No need to restart your console - just add `os.environ['UNSLOTH_RETURN_LOGITS'] = '1'` before trainer.train() and re-run the cell!"

def raise_logits_error(*args, **kwargs): raise NotImplementedError(LOGITS_ERROR_STRING)
def return_none(*args, **kwargs): return None
class EmptyLogits:
    def __init__(self): return
    def raise_getattr_error(self, attr):
        if attr == "to": return return_none
        # A catch-all __getattr__ makes hasattr() true for every name, dunders included, so the
        # sentinel answers yes to protocol probes it cannot honour. torch.distributed's output cast
        # tests `hasattr(x, "__dataclass_fields__")` and then calls `dataclasses.replace(x)` on
        # whatever said yes, so with FSDP2 mixed precision every step died in
        # `TypeError: replace() should be called on dataclass instances` (unsloth#409, reached
        # through `_fsdp_state._cast_output_dtype`). Protocol probes get an honest AttributeError;
        # ordinary attribute access still gets the callable that explains UNSLOTH_RETURN_LOGITS.
        if len(attr) > 4 and attr.startswith("__") and attr.endswith("__"):
            raise AttributeError(f"{type(self).__name__!r} object has no attribute {attr!r}")
        return raise_logits_error
    __getitem__ = raise_logits_error
    __getattr__ = raise_getattr_error
    def __repr__(self): return LOGITS_ERROR_STRING
    def __str__ (self): return LOGITS_ERROR_STRING
    # Stateless pickling so accelerate gather_object works on the sentinel
    def __reduce__(self): return (type(self), ())
    # Gathered copies must compare equal in accelerate debug mode
    def __eq__(self, other): return type(other).__name__ == "EmptyLogits"
    __hash__ = object.__hash__
pass
EMPTY_LOGITS = EmptyLogits()
functions = dir(torch.Tensor)
for j, function in enumerate(functions):
    if function.startswith("__") and function.endswith("__"):
        exec(f"def raise_{j}(*args, **kwargs): print('{function}')", globals(), locals())
        try: exec(f"EMPTY_LOGITS.{function} = raise_{j}", globals(), locals())
        except: continue
pass
# The loop above stomps pickle hooks with stubs returning None; restore them.
for function in ("__reduce__", "__reduce_ex__", "__getstate__", "__setstate__"):
    try: delattr(EMPTY_LOGITS, function)
    except Exception: pass
pass


def mask_attention_mask_out(labels = None, attention_mask = None):
    # Only a mask over the labels' own positions: MusicGen's attention_mask is the text encoder's,
    # while its labels are decoder codebook frames.
    if (
        labels is not None and attention_mask is not None
        and tuple(attention_mask.shape) == tuple(labels.shape)
    ):
        attention_mask = attention_mask.to(device = labels.device)
        labels[attention_mask == 0] = -100
    return labels
pass


from torch import Tensor
import torch
import torch.nn as nn
from torch.nn import functional as F
from unsloth_zoo.temporary_patches.utils import torch_compiler_disable_unless_decode
from unsloth_zoo.temporary_patches.inkling2 import inkling2_residual_eager_unless_decode
from unsloth_zoo.temporary_patches.common import torch_compile
from typing import Any, List, Optional, Tuple, Union, Dict, Set, Callable
from transformers.models.inkling2_loop.modeling_inkling2_loop import (F, Callable, torch, nn, init, ACT2FN, Cache, GenerationMixin, find_first_full_attention_index, BaseModelOutputWithPooling, ALL_ATTENTION_FUNCTIONS, PreTrainedModel, slice_logits_to_keep, Unpack, TransformersKwargs, can_return_tuple, deprecate_kwarg, Inkling2LoopConfig, Inkling2LoopTextConfig, Inkling2LoopPreTrainedModel, Inkling2LoopCausalLMOutputWithPast, Inkling2LoopModel, Inkling2LoopForConditionalGeneration, Inkling2LoopShortConvolution, Inkling2LoopDynamicShortConvolution, Inkling2LoopExperts, Inkling2LoopBlockAttentionResidual)

@torch_compiler_disable_unless_decode
def Inkling2LoopUnweightedRMSNorm_forward(self, hidden_states: torch.Tensor) -> torch.Tensor:
    input_dtype = hidden_states.dtype
    hidden_states = hidden_states.float()
    hidden_states = hidden_states * torch.rsqrt(
        hidden_states.square().mean(-1, keepdim=True) + self.variance_epsilon
    )
    return hidden_states.to(input_dtype)

class Inkling2LoopUnweightedRMSNorm(nn.Module):
    def __init__(self, eps: float = 1.0e-6):
        super().__init__()
        self.variance_epsilon = eps

    def forward(self, hidden_states: torch.Tensor) -> torch.Tensor:
        return Inkling2LoopUnweightedRMSNorm_forward(self, hidden_states=hidden_states)


@torch_compiler_disable_unless_decode
def Inkling2LoopMessageGate_forward(self, hidden_states: torch.Tensor, message: torch.Tensor) -> torch.Tensor:
    hidden_states, message = hidden_states.float(), message.float()
    gate_hidden_states = torch.cat([self.norm(hidden_states), self.norm(message)], dim=-1)
    gate_hidden_states = self.down_proj(gate_hidden_states.to(self.down_proj.weight.dtype)).float()

    forget_gate = torch.tanh(self.forget_gate_proj(gate_hidden_states))
    message_gate = torch.tanh(self.message_gate_proj(gate_hidden_states))
    return (1 - forget_gate) * hidden_states + message_gate * message

class Inkling2LoopMessageGate(nn.Module):
    """Mixes hidden states and message as  `(1 - forget_gate) * hidden_states + message_gate * message`"""

    def __init__(self, config: Inkling2LoopTextConfig):
        super().__init__()
        self.norm = Inkling2LoopUnweightedRMSNorm(eps=config.rms_norm_eps)
        self.down_proj = nn.Linear(2 * config.hidden_size, config.loop_gate_rank, bias=False)
        self.forget_gate_proj = nn.Linear(config.loop_gate_rank, config.hidden_size, bias=False, dtype=torch.float32)
        self.message_gate_proj = nn.Linear(config.loop_gate_rank, config.hidden_size, bias=False, dtype=torch.float32)

    def forward(self, hidden_states: torch.Tensor, message: torch.Tensor) -> torch.Tensor:
        return Inkling2LoopMessageGate_forward(self, hidden_states=hidden_states, message=message)


def repeat_kv(hidden_states: torch.Tensor, n_rep: int) -> torch.Tensor:
    """
    This is the equivalent of torch.repeat_interleave(x, dim=1, repeats=n_rep). The hidden states go from (batch,
    num_key_value_heads, seqlen, head_dim) to (batch, num_attention_heads, seqlen, head_dim)
    """
    batch, num_key_value_heads, slen, head_dim = hidden_states.shape
    if n_rep == 1:
        return hidden_states
    hidden_states = hidden_states[:, :, None, :, :].expand(batch, num_key_value_heads, n_rep, slen, head_dim)
    return hidden_states.reshape(batch, num_key_value_heads * n_rep, slen, head_dim)


def eager_attention_forward(
    module: nn.Module,
    query: torch.Tensor,
    key: torch.Tensor,
    value: torch.Tensor,
    attention_mask: torch.Tensor | None,
    scaling: float,
    dropout: float = 0.0,
    position_bias: torch.Tensor | None = None,
    sinks: torch.Tensor | None = None,
    **kwargs,
):
    key_states = repeat_kv(key, module.num_key_value_groups)
    value_states = repeat_kv(value, module.num_key_value_groups)

    attn_weights = torch.matmul(query, key_states.transpose(2, 3)) * scaling
    if position_bias is not None:
        attn_weights = attn_weights + position_bias
    if attention_mask is not None:

        if isinstance(attention_mask, dict):

            attention_mask = attention_mask.get(getattr(module, 'layer_type', None), None)

        if attention_mask is not None:

            attn_weights = attn_weights + attention_mask

    if sinks is not None:
        # The sink is one extra logit per query with a zero value: it only absorbs probability mass
        combined_logits = torch.cat([attn_weights, sinks], dim=-1).float()
        attn_weights = F.softmax(combined_logits, dim=-1, dtype = torch.float32).to(combined_logits.dtype)[..., :-1].to(query.dtype)
    else:
        attn_weights = F.softmax(attn_weights, dim=-1, dtype=torch.float32).to(query.dtype)
    attn_weights = nn.functional.dropout(attn_weights, p=dropout, training=module.training)
    attn_output = torch.matmul(attn_weights, value_states)
    attn_output = attn_output.transpose(1, 2).contiguous()

    return attn_output, attn_weights


@torch_compiler_disable_unless_decode
def Inkling2LoopMessageAttentionResidual_forward(
    self, block_states: torch.Tensor, partial_block_states: torch.Tensor, loop_layer_idx: int
) -> torch.Tensor:
    stacked_states = torch.cat([block_states, partial_block_states.unsqueeze(-2)], dim=-2).float()
    stacked_states = self.norm(stacked_states)

    hidden_size = stacked_states.shape[-1]
    query_states = self.query[loop_layer_idx].float()
    query_states = query_states.expand(*stacked_states.shape[:-2], -1, -1)
    attention_interface: Callable = ALL_ATTENTION_FUNCTIONS.get_interface(
        self.config._attn_implementation, eager_attention_forward
    )
    attn_output, _ = attention_interface(
        self, query_states, stacked_states, stacked_states, None, scaling=hidden_size**-0.5
    )
    return attn_output.transpose(1, 2)

class Inkling2LoopMessageAttentionResidual(nn.Module):
    """Retrieves messages from the block states of the previous block using learned queries."""

    def __init__(self, config: Inkling2LoopTextConfig):
        super().__init__()
        # one query per message (query, key, value and mlp) for each loop layer
        shape = (config.loop_layer_index_end - config.loop_layer_index_start, 4, config.hidden_size)
        self.query = nn.Parameter(torch.zeros(*shape, dtype=torch.float32))
        self.norm = Inkling2LoopUnweightedRMSNorm()
        self.config = config
        self.num_key_value_groups = 1
        self.is_causal = False

    def forward(
        self, block_states: torch.Tensor, partial_block_states: torch.Tensor, loop_layer_idx: int
    ) -> torch.Tensor:
        return Inkling2LoopMessageAttentionResidual_forward(self, block_states=block_states, partial_block_states=partial_block_states, loop_layer_idx=loop_layer_idx)


@torch_compiler_disable_unless_decode
def Inkling2LoopL2Clip_forward(self, hidden_states: torch.Tensor) -> torch.Tensor:
    input_dtype = hidden_states.dtype
    hidden_states = hidden_states.float()
    norm = torch.linalg.vector_norm(hidden_states, dim=-1, keepdim=True)
    return (hidden_states * (self.threshold / (norm + 1e-6)).clamp(max=1.0)).to(input_dtype)

class Inkling2LoopL2Clip(nn.Module):
    """Scales each head vector down to `threshold` when its L2 norm is larger; shorter vectors are unchanged."""

    def __init__(self, threshold: float):
        super().__init__()
        self.threshold = threshold

    def forward(self, hidden_states: torch.Tensor) -> torch.Tensor:
        return Inkling2LoopL2Clip_forward(self, hidden_states=hidden_states)


@torch_compiler_disable_unless_decode
def Inkling2LoopScaledL2Clip_forward(self, hidden_states: torch.Tensor, position_ids: torch.Tensor | None = None) -> torch.Tensor:
    input_dtype = hidden_states.dtype
    hidden_states = hidden_states.float() * self.scale.float()
    norm = torch.linalg.vector_norm(hidden_states, dim=-1, keepdim=True)
    return (hidden_states * (self.threshold / (norm + 1e-6)).clamp(max=1.0)).to(input_dtype)

class Inkling2LoopScaledL2Clip(nn.Module):
    """`Inkling2LoopL2Clip` applied after a learned scale."""

    def __init__(self, num_heads: int, head_dim: int, threshold: float):
        super().__init__()
        self.threshold = threshold
        self.scale = nn.Parameter(torch.ones(num_heads, head_dim))

    def forward(self, hidden_states: torch.Tensor, position_ids: torch.Tensor | None = None) -> torch.Tensor:
        return Inkling2LoopScaledL2Clip_forward(self, hidden_states=hidden_states, position_ids=position_ids)


@torch_compiler_disable_unless_decode
def Inkling2LoopLogScale_forward(self, hidden_states: torch.Tensor, position_ids: torch.Tensor) -> torch.Tensor:
    input_dtype = hidden_states.dtype
    scale = 1.0 + self.log_scaling_alpha * torch.log(
        ((position_ids + 1).float() / self.log_scaling_n_floor).clamp(min=1.0)
    )
    return (hidden_states.float() * scale[..., None, None]).to(input_dtype)

class Inkling2LoopLogScale(nn.Module):
    """
    Scales the per-head states by `tau = 1 + log_scaling_alpha * log(max((position + 1) / log_scaling_n_floor, 1))`.
    """

    def __init__(self, config: Inkling2LoopTextConfig):
        super().__init__()
        self.log_scaling_alpha = config.log_scaling_alpha
        self.log_scaling_n_floor = config.log_scaling_n_floor

    def forward(self, hidden_states: torch.Tensor, position_ids: torch.Tensor) -> torch.Tensor:
        return Inkling2LoopLogScale_forward(self, hidden_states=hidden_states, position_ids=position_ids)


@torch_compiler_disable_unless_decode
def Inkling2LoopLogScaledL2Clip_forward(self, hidden_states: torch.Tensor, position_ids: torch.Tensor) -> torch.Tensor:
    input_dtype = hidden_states.dtype
    hidden_states = self.l2_clip(hidden_states.float() * self.scale.float()).to(input_dtype)
    return self.log_scale(hidden_states, position_ids)

class Inkling2LoopLogScaledL2Clip(nn.Module):
    """`Inkling2LoopScaledL2Clip` followed by `Inkling2LoopLogScale`."""

    # trf-ignore: TRF029 (num_heads and head_dim depend on the attention layer type)
    def __init__(self, config: Inkling2LoopTextConfig, num_heads: int, head_dim: int, threshold: float):
        super().__init__()
        self.scale = nn.Parameter(torch.ones(num_heads, head_dim))
        self.l2_clip = Inkling2LoopL2Clip(threshold)
        self.log_scale = Inkling2LoopLogScale(config)

    def forward(self, hidden_states: torch.Tensor, position_ids: torch.Tensor) -> torch.Tensor:
        return Inkling2LoopLogScaledL2Clip_forward(self, hidden_states=hidden_states, position_ids=position_ids)


@torch_compiler_disable_unless_decode
def Inkling2LoopRelativePositionBias_forward(
    self, hidden_states: torch.Tensor, relative_distance: torch.Tensor, position_ids: torch.Tensor
) -> torch.Tensor:
    relative_states = self.linear(hidden_states).view(*hidden_states.shape[:-1], self.num_heads, -1)
    relative_states = self.norm(relative_states, position_ids)

    # relative_states: [batch, q_len, num_heads, d_rel] -> bias: [batch, num_heads, q_len, kv_len]
    rel_logits = (relative_states @ self.proj).transpose(1, 2)
    gather_index = relative_distance.clamp(0, self.rel_extent - 1).expand(*rel_logits.shape[:2], -1, -1)
    position_bias = rel_logits.gather(-1, gather_index)
    return position_bias.masked_fill((relative_distance < 0) | (relative_distance >= self.rel_extent), 0.0)

class Inkling2LoopRelativePositionBias(nn.Module):
    """
    Hidden-states conditioned relative position bias. `linear` and `norm` give each token per-head `relative_states`
    that mix the trained bank of bias-vs-distance profiles in `proj` into one bias value per backward distance. The
    bias is zero outside `0 <= distance < rel_extent`. With `log_scaling`, the relative states are also scaled by
    `Inkling2LoopLogScale`.
    """

    # trf-ignore: TRF029 (num_heads depends on the attention layer type)
    def __init__(self, config: Inkling2LoopTextConfig, num_heads: int, rel_extent: int, log_scaling: bool):
        super().__init__()
        self.num_heads = num_heads
        self.rel_extent = rel_extent
        self.linear = nn.Linear(config.hidden_size, num_heads * config.d_rel, bias=False)
        self.norm = (
            Inkling2LoopLogScaledL2Clip(config, num_heads, config.d_rel, config.rel_l2_clip_threshold)
            if log_scaling
            else Inkling2LoopScaledL2Clip(num_heads, config.d_rel, config.rel_l2_clip_threshold)
        )
        self.proj = nn.Parameter(torch.empty(config.d_rel, rel_extent))

    def forward(
        self, hidden_states: torch.Tensor, relative_distance: torch.Tensor, position_ids: torch.Tensor
    ) -> torch.Tensor:
        return Inkling2LoopRelativePositionBias_forward(self, hidden_states=hidden_states, relative_distance=relative_distance, position_ids=position_ids)


def apply_mask_to_padding_states(hidden_states, attention_mask):
    """
    Tunes out the hidden states for padding tokens, see https://github.com/state-spaces/mamba/issues/66
    """
    # NOTE: attention mask is a 2D boolean tensor
    if attention_mask is not None:
        dtype = hidden_states.dtype
        hidden_states = (hidden_states * attention_mask[:, :, None]).to(dtype)

    return hidden_states


@torch_compiler_disable_unless_decode
def Inkling2LoopQueryProjection_forward(self, hidden_states: torch.Tensor, position_ids: torch.Tensor) -> torch.Tensor:
    states = self.linear(hidden_states)
    states = states.view(*states.shape[:-1], -1, self.head_dim)
    return self.norm(states, position_ids).transpose(1, 2)

class Inkling2LoopQueryProjection(nn.Module):
    """Returns query states of the attention layers."""

    # trf-ignore: TRF029 (num_heads and head_dim depend on the attention layer type)
    def __init__(self, config: Inkling2LoopTextConfig, num_heads: int, head_dim: int, log_scaling: bool):
        super().__init__()
        self.head_dim = head_dim
        self.linear = nn.Linear(config.hidden_size, num_heads * head_dim, bias=False)
        self.norm = (
            Inkling2LoopLogScaledL2Clip(config, num_heads, head_dim, config.qk_l2_clip_threshold)
            if log_scaling
            else Inkling2LoopScaledL2Clip(num_heads, head_dim, config.qk_l2_clip_threshold)
        )

    def forward(self, hidden_states: torch.Tensor, position_ids: torch.Tensor) -> torch.Tensor:
        return Inkling2LoopQueryProjection_forward(self, hidden_states=hidden_states, position_ids=position_ids)


@torch_compiler_disable_unless_decode
def Inkling2LoopKeyValueProjection_forward(
    self,
    hidden_states: torch.Tensor,
    cache: Cache | None = None,
    conv_mask: torch.Tensor | None = None,
    cache_offset: int = 0,
    **kwargs: Unpack[TransformersKwargs],
) -> torch.Tensor:
    states = self.linear(hidden_states)
    states = self.sconv(
        states, hidden_states, cache=cache, conv_mask=conv_mask, cache_offset=cache_offset, **kwargs
    )
    states = states.view(*states.shape[:-1], -1, self.head_dim)
    return self.norm(states).transpose(1, 2)

class Inkling2LoopKeyValueProjection(nn.Module):
    """Returns key or value states of the attention layers."""

    # trf-ignore: TRF029 (num_heads and head_dim depend on the attention layer type)
    def __init__(
        self,
        config: Inkling2LoopTextConfig,
        num_heads: int,
        head_dim: int,
        layer_idx: int,
        conv_idx: int,
        is_key: bool,
        dynamic: bool = False,
    ):
        super().__init__()
        self.head_dim = head_dim
        self.linear = nn.Linear(config.hidden_size, num_heads * head_dim, bias=False)
        self.sconv = (
            Inkling2LoopDynamicShortConvolution(
                num_heads * head_dim,
                config.hidden_size,
                num_heads,
                config.sconv_kernel_size,
                layer_idx,
                conv_idx=conv_idx,
            )
            if dynamic
            else Inkling2LoopShortConvolution(
                num_heads * head_dim, config.sconv_kernel_size, layer_idx, conv_idx=conv_idx
            ).to(dtype=torch.float32)
        )
        self.norm = (
            Inkling2LoopL2Clip(config.qk_l2_clip_threshold)
            if is_key
            else Inkling2LoopUnweightedRMSNorm(eps=config.rms_norm_eps)
        )

    def forward(
        self,
        hidden_states: torch.Tensor,
        cache: Cache | None = None,
        conv_mask: torch.Tensor | None = None,
        cache_offset: int = 0,
        **kwargs: Unpack[TransformersKwargs],
    ) -> torch.Tensor:
        return Inkling2LoopKeyValueProjection_forward(self, hidden_states=hidden_states, cache=cache, conv_mask=conv_mask, cache_offset=cache_offset, **kwargs)


@torch_compiler_disable_unless_decode
def Inkling2LoopGatedOutputProjection_forward(self, attn_output: torch.Tensor, hidden_states: torch.Tensor) -> torch.Tensor:
    gate = torch.sigmoid(self.gate_proj(hidden_states).float())
    attn_output = (attn_output.float() * gate).to(attn_output.dtype)
    return self.linear(attn_output)

class Inkling2LoopGatedOutputProjection(nn.Module):
    """Output projection of the attention layers, applied after gating the attention output with a sigmoid of the layer input."""

    # trf-ignore: TRF029 (num_heads and head_dim depend on the attention layer type)
    def __init__(self, config: Inkling2LoopTextConfig, num_heads: int, head_dim: int):
        super().__init__()
        self.gate_proj = nn.Linear(config.hidden_size, num_heads * head_dim, bias=False)
        self.linear = nn.Linear(num_heads * head_dim, config.hidden_size, bias=False)

    def forward(self, attn_output: torch.Tensor, hidden_states: torch.Tensor) -> torch.Tensor:
        return Inkling2LoopGatedOutputProjection_forward(self, attn_output=attn_output, hidden_states=hidden_states)


@torch_compiler_disable_unless_decode
def Inkling2LoopRMSNorm_forward(self, hidden_states) -> torch.Tensor:
    input_dtype = hidden_states.dtype
    hidden_states = hidden_states.to(torch.float32)
    variance = hidden_states.pow(2).mean(-1, keepdim=True)
    hidden_states = hidden_states * torch.rsqrt(variance + self.variance_epsilon)
    return (self.weight * hidden_states).to(input_dtype)  # main diff with Llama

class Inkling2LoopRMSNorm(nn.Module):
    def __init__(self, hidden_size, eps: float = 1e-6) -> None:
        """
        Inkling2LoopRMSNorm is equivalent to T5LayerNorm
        """
        super().__init__()
        self.weight = nn.Parameter(torch.ones(hidden_size))
        self.variance_epsilon = eps

    def forward(self, hidden_states) -> torch.Tensor:
        return Inkling2LoopRMSNorm_forward(self, hidden_states=hidden_states)

    def extra_repr(self):
        return f"{tuple(self.weight.shape)}, eps={self.variance_epsilon}"


@torch_compiler_disable_unless_decode
def Inkling2LoopSoftcap_forward(self, hidden_states: torch.Tensor) -> torch.Tensor:
    return torch.tanh(hidden_states / self.softcap) * self.softcap

class Inkling2LoopSoftcap(nn.Module):
    def __init__(self, softcap: float):
        super().__init__()
        self.softcap = softcap

    def forward(self, hidden_states: torch.Tensor) -> torch.Tensor:
        return Inkling2LoopSoftcap_forward(self, hidden_states=hidden_states)


@torch_compiler_disable_unless_decode
def Inkling2LoopSoftcappedSwiGLU_forward(self, gate: torch.Tensor, up: torch.Tensor) -> torch.Tensor:
    input_dtype = gate.dtype
    gate, up = gate.float(), up.float()
    return (self.gate_softcap(gate) * torch.sigmoid(gate) * self.up_softcap(up)).to(input_dtype)

class Inkling2LoopSoftcappedSwiGLU(nn.Module):
    """SwiGLU where the sigmoid sees the raw gate and the softcaps only bound the linear gate factor and `up`."""

    def __init__(self, config: Inkling2LoopTextConfig):
        super().__init__()
        self.gate_softcap = Inkling2LoopSoftcap(config.mlp_gate_softcap)
        self.up_softcap = Inkling2LoopSoftcap(config.mlp_up_softcap)

    def forward(self, gate: torch.Tensor, up: torch.Tensor) -> torch.Tensor:
        return Inkling2LoopSoftcappedSwiGLU_forward(self, gate=gate, up=up)


@torch_compiler_disable_unless_decode
def Inkling2LoopSparseMoeBlock_forward(self, hidden_states: torch.Tensor) -> torch.Tensor:
    batch_size, sequence_length, hidden_dim = hidden_states.shape
    hidden_states_reshaped = hidden_states.view(-1, hidden_dim)
    _, routing_weights, selected_experts = self.gate(hidden_states_reshaped)
    final_hidden_states = self.experts(hidden_states_reshaped, selected_experts, routing_weights)
    return final_hidden_states.reshape(batch_size, sequence_length, hidden_dim)

class Inkling2LoopSparseMoeBlock(nn.Module):
    def __init__(self, config: Inkling2LoopConfig):
        super().__init__()
        self.experts = Inkling2LoopExperts(config)
        self.gate = Inkling2LoopTopKRouter(config)

    def forward(self, hidden_states: torch.Tensor) -> torch.Tensor:
        return Inkling2LoopSparseMoeBlock_forward(self, hidden_states=hidden_states)


@inkling2_residual_eager_unless_decode
def Inkling2LoopBlockAttentionResidual_forward(self, block_states: torch.Tensor, partial_block_states: torch.Tensor) -> tuple[torch.Tensor, ...]:
    stacked_states = torch.cat([block_states, partial_block_states.unsqueeze(-2)], dim=-2).float()
    stacked_states = self.norm(stacked_states)

    hidden_size = stacked_states.shape[-1]
    # (batch, seq_len, num_queries, hidden_size), the same queries at every position
    query_states = self.query.float().view(-1, hidden_size).expand(*stacked_states.shape[:-2], -1, -1)

    attention_interface: Callable = ALL_ATTENTION_FUNCTIONS.get_interface(
        self.config._attn_implementation, eager_attention_forward
    )

    attn_output, _ = attention_interface(
        self, query_states, stacked_states, stacked_states, None, scaling=hidden_size**-0.5
    )
    return attn_output.transpose(1, 2).unbind(-2)

class Inkling2LoopBlockAttentionResidual(nn.Module):
    def __init__(self, config: Inkling2LoopTextConfig, num_queries: int = 1):
        super().__init__()
        shape = (config.hidden_size,) if num_queries == 1 else (num_queries, config.hidden_size)
        self.query = nn.Parameter(torch.zeros(*shape, dtype=torch.float32))
        self.norm = Inkling2LoopUnweightedRMSNorm()
        self.config = config
        self.num_key_value_groups = 1
        self.is_causal = False

    def forward(self, block_states: torch.Tensor, partial_block_states: torch.Tensor) -> tuple[torch.Tensor, ...]:
        return Inkling2LoopBlockAttentionResidual_forward(self, block_states=block_states, partial_block_states=partial_block_states)


@torch_compiler_disable_unless_decode
def Inkling2LoopTopKRouter_forward(self, hidden_states: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    # routing runs in fp32, as in the original
    hidden_states = hidden_states.float()
    flat = hidden_states.reshape(-1, self.hidden_dim)
    logits = F.linear(flat, self.weight)
    scores = self.score_fn(logits)
    indices = torch.topk(scores + self.e_score_correction_bias, self.top_k, dim=-1, sorted=False).indices
    weights = scores.gather(1, indices)
    weights = weights / (weights.sum(dim=-1, keepdim=True) + 1e-20)
    return logits, weights * self.routed_scaling_factor, indices

class Inkling2LoopTopKRouter(nn.Module):
    def __init__(self, config: Inkling2LoopTextConfig):
        super().__init__()
        self.top_k = config.num_experts_per_tok
        self.num_experts = config.num_local_experts
        self.hidden_dim = config.hidden_size
        self.weight = nn.Parameter(torch.empty(self.num_experts, self.hidden_dim, dtype=torch.float32))
        self.score_fn = ACT2FN[config.scoring_func]
        self.routed_scaling_factor = config.routed_scaling_factor
        self.e_score_correction_bias = nn.Buffer(torch.zeros(self.num_experts, dtype=torch.float32))

    def forward(self, hidden_states: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        return Inkling2LoopTopKRouter_forward(self, hidden_states=hidden_states)


def get_relative_distance(inputs_embeds: torch.Tensor, cache: Cache | None, is_sliding: bool) -> torch.Tensor:
    """
    Distance from each query position to each key position, of shape `(query_length, key_length)`, for the full or
    sliding attention layers. The sizes and offsets come from the same cache layer as for the attention masks.
    """
    q_length = inputs_embeds.shape[1]
    if cache is None:
        kv_length, kv_offset, q_offset = q_length, 0, 0
    else:
        if not is_sliding:
            layer_idx = find_first_full_attention_index(cache)
        elif True in cache.is_sliding:
            layer_idx = cache.is_sliding.index(True)
        else:
            layer_idx = 0
        kv_length, kv_offset = cache.get_mask_sizes(q_length, layer_idx)
        q_offset = cache.get_query_offset(layer_idx)
    q_positions = torch.arange(q_length, device=inputs_embeds.device) + q_offset
    kv_positions = torch.arange(kv_length, device=inputs_embeds.device) + kv_offset
    return q_positions[:, None] - kv_positions[None, :]


@torch_compiler_disable_unless_decode
@can_return_tuple
@deprecate_kwarg("past_key_values", "5.40.0", new_name="cache")
def Inkling2LoopForConditionalGeneration_forward(
    self,
    input_ids: torch.LongTensor | None = None,
    pixel_values: torch.Tensor | None = None,
    image_grid_thw: torch.LongTensor | None = None,
    attention_mask: torch.Tensor | None = None,
    position_ids: torch.LongTensor | None = None,
    cache: Cache | None = None,
    inputs_embeds: torch.Tensor | None = None,
    labels: torch.LongTensor | None = None,
    use_cache: bool | None = None,
    logits_to_keep: int | torch.Tensor = 0,
    mm_encoder_outputs: dict[str, BaseModelOutputWithPooling] | None = None,
    **kwargs: Unpack[TransformersKwargs],
) -> tuple | Inkling2LoopCausalLMOutputWithPast:
    r"""
    image_grid_thw (`torch.LongTensor` of shape `(num_images, 3)`, *optional*):
        Temporal, height and width of each image, counted in language model image tokens.

    Example:

    ```python
    >>> import torch
    >>> from transformers import AutoProcessor, Inkling2LoopForConditionalGeneration

    >>> processor = AutoProcessor.from_pretrained("thinkingmachines/Inkling-2-Mini")
    >>> model = Inkling2LoopForConditionalGeneration.from_pretrained(
    ...     "thinkingmachines/Inkling-2-Mini", dtype=torch.bfloat16, device_map="auto"
    ... )

    >>> messages = [
    ...     {
    ...         "role": "user",
    ...         "content": [
    ...             {
    ...                 "type": "image",
    ...                 "image": "https://huggingface.co/datasets/huggingface/documentation-images/resolve/main/pipeline-cat-chonk.jpeg",
    ...             },
    ...             {"type": "text", "text": "What animal is in this image, and where is it?"},
    ...         ],
    ...     },
    ... ]

    >>> inputs = processor.apply_chat_template(
    ...     messages,
    ...     tokenize=True,
    ...     add_generation_prompt=True,
    ...     return_dict=True,
    ...     return_tensors="pt",
    ... ).to(model.device)
    >>> input_len = inputs["input_ids"].shape[-1]

    >>> outputs = model.generate(**inputs, max_new_tokens=1024)
    >>> print(processor.decode(outputs[0][input_len:], skip_special_tokens=False))
    ```
    """
    outputs = self.model(
        input_ids=input_ids,
        pixel_values=pixel_values,
        image_grid_thw=image_grid_thw,
        attention_mask=attention_mask,
        position_ids=position_ids,
        cache=cache,
        inputs_embeds=inputs_embeds,
        use_cache=use_cache,
        mm_encoder_outputs=mm_encoder_outputs,
        **kwargs,
    )

    hidden_states = slice_logits_to_keep(outputs.last_hidden_state, logits_to_keep)

    if labels is not None:
        if os.environ.get('UNSLOTH_RETURN_LOGITS', '0') == '1' or not _fuses_model(self) or (not _can_fuse_loss(self.loss_function)) or (not (isinstance(self.logit_softcap.softcap, (int, float)) and self.logit_softcap.softcap != 0)):
            logits = self.lm_head(hidden_states).float()
            logits = self.logit_softcap(logits)
            loss = self.loss_function(logits=logits, labels=labels, vocab_size=logits.shape[-1], **kwargs)
        else:
            loss = unsloth_fused_lm_head_loss(hidden_states, self.lm_head, labels, vocab_size=None, logit_softcapping=self.logit_softcap.softcap, accelerator_scaler=getattr(self, 'accelerator_scaler', None), **kwargs)
            logits = EMPTY_LOGITS
    else:
        logits = self.lm_head(hidden_states).float()
        logits = self.logit_softcap(logits)
        loss = None

    return Inkling2LoopCausalLMOutputWithPast(
        loss=loss,
        logits=logits,
        cache=outputs.cache,
        hidden_states=outputs.hidden_states,
        attentions=outputs.attentions,
        image_outputs=outputs.image_outputs,
        video_outputs=outputs.video_outputs,
        router_logits=outputs.router_logits,
    )

class Inkling2LoopForConditionalGeneration(Inkling2LoopPreTrainedModel, GenerationMixin):
    # `embed` and `unembed` are separate tensors in the checkpoints, never tied
    _tied_weights_keys = {}
    _tp_plan = {"lm_head": "rowwise_split_input"}
    # we are filtering the logits/labels so we shouldn't divide the loss based on num_items_in_batch
    # Fix: https://github.com/huggingface/transformers/issues/40564
    accepts_loss_kwargs = False
    input_modalities = ("image", "text")

    def __init__(self, config: Inkling2LoopConfig):
        super().__init__(config)
        self.model = Inkling2LoopModel(config)
        self.lm_head = nn.Linear(config.text_config.hidden_size, config.text_config.unpadded_vocab_size, bias=False)
        self.logit_softcap = Inkling2LoopSoftcap(config.text_config.final_logit_softcapping)
        self.post_init()

    def get_image_features(
        self, pixel_values: torch.Tensor, image_grid_thw: torch.LongTensor, **kwargs: Unpack[TransformersKwargs]
    ):
        return self.model.get_image_features(pixel_values, image_grid_thw, **kwargs)


    def forward(
        self,
        input_ids: torch.LongTensor | None = None,
        pixel_values: torch.Tensor | None = None,
        image_grid_thw: torch.LongTensor | None = None,
        attention_mask: torch.Tensor | None = None,
        position_ids: torch.LongTensor | None = None,
        cache: Cache | None = None,
        inputs_embeds: torch.Tensor | None = None,
        labels: torch.LongTensor | None = None,
        use_cache: bool | None = None,
        logits_to_keep: int | torch.Tensor = 0,
        mm_encoder_outputs: dict[str, BaseModelOutputWithPooling] | None = None,
        **kwargs: Unpack[TransformersKwargs],
    ) -> tuple | Inkling2LoopCausalLMOutputWithPast:
        return Inkling2LoopForConditionalGeneration_forward(self, input_ids=input_ids, pixel_values=pixel_values, image_grid_thw=image_grid_thw, attention_mask=attention_mask, position_ids=position_ids, cache=cache, inputs_embeds=inputs_embeds, labels=labels, use_cache=use_cache, logits_to_keep=logits_to_keep, mm_encoder_outputs=mm_encoder_outputs, **kwargs)
