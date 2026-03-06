"""
Hugging Face Trainer-based base model pretraining for nanochat.

Example:
torchrun --standalone --nproc_per_node=8 -m huggingface.train_base -- \
  --depth=12 \
  --run=dummy
"""

import os

os.environ["PYTORCH_ALLOC_CONF"] = "expandable_segments:True"

import json
import math
import threading
import time
from collections import deque
from contextlib import contextmanager, nullcontext
from dataclasses import asdict, dataclass
from typing import Optional

import torch
from torch.utils.data import DataLoader, IterableDataset
from transformers import HfArgumentParser, Trainer, TrainerCallback, TrainingArguments, set_seed

from nanochat.common import (
    autodetect_device_type,
    compute_cleanup,
    get_base_dir,
    get_dist_info,
    get_peak_flops,
    print0,
    print_banner,
)
from nanochat.dataloader import (
    tokenizing_distributed_data_loader_bos_bestfit,
    tokenizing_distributed_data_loader_with_state_bos_bestfit,
)
from nanochat.flash_attention import HAS_COMPILED_FLEX_ATTN, HAS_FA3, HAS_FLEX_ATTN
from nanochat.gpt import GPT, GPTConfig
from nanochat.loss_eval import evaluate_bpb
from nanochat.tokenizer import get_token_bytes, get_tokenizer
from scripts.base_eval import evaluate_core


@dataclass
class NanochatArguments:
    # Logging / naming
    run: str = "dummy"
    model_tag: Optional[str] = None
    # Runtime
    device_type: str = ""  # cuda|cpu|mps (empty => autodetect)
    # Model architecture
    depth: int = 20
    aspect_ratio: int = 64
    head_dim: int = 128
    max_seq_len: int = 2048
    window_pattern: str = "SSSL"
    # FP8
    fp8: bool = False
    fp8_recipe: str = "tensorwise"
    # Training horizon
    num_iterations: int = -1
    target_flops: float = -1.0
    target_param_data_ratio: float = 10.5
    # Batching
    device_batch_size: int = 32
    total_batch_size: int = -1
    # Optimization
    embedding_lr: float = 0.3
    unembedding_lr: float = 0.004
    matrix_lr: float = 0.02
    scalar_lr: float = 0.5
    muon_weight_decay: float = 0.2
    nano_adam_beta1: float = 0.8
    nano_adam_beta2: float = 0.95
    lr_warmup_ratio: float = 0.0
    warmdown_ratio: float = 0.5
    final_lr_frac: float = 0.0
    # Evaluation / checkpoints
    eval_every: int = 250
    eval_tokens: int = 40 * 524288
    core_metric_every: int = 2000
    core_metric_max_per_task: int = 500
    save_every: int = -1
    # Dataloader controls (thin wrapper over current nanochat dataloader)
    tokenizer_threads: int = 4
    tokenizer_batch_size: int = 128
    buffer_size: int = 1000
    heartbeat_micro_steps: int = 1
    heartbeat_seconds: int = 10
    micro_step_logs: int = 0
    eta_skip_steps: int = 5
    eta_window: int = 20


def unwrap_model(model: torch.nn.Module) -> torch.nn.Module:
    """Unwrap DDP / torch.compile wrappers to the base GPT module."""
    out = model
    while hasattr(out, "module"):
        out = out.module
    if hasattr(out, "_orig_mod"):
        out = out._orig_mod
    return out


def get_scaling_params(model: GPT) -> int:
    counts = model.num_scaling_params()
    return counts["transformer_matrices"] + counts["lm_head"]


def build_model_for_depth(args: NanochatArguments, vocab_size: int, depth: int, device: torch.device) -> GPT:
    """Build and initialize GPT for the given depth on `device`."""
    base_dim = depth * args.aspect_ratio
    model_dim = ((base_dim + args.head_dim - 1) // args.head_dim) * args.head_dim
    num_heads = model_dim // args.head_dim
    config = GPTConfig(
        sequence_len=args.max_seq_len,
        vocab_size=vocab_size,
        n_layer=depth,
        n_head=num_heads,
        n_kv_head=num_heads,
        n_embd=model_dim,
        window_pattern=args.window_pattern,
    )
    with torch.device("meta"):
        model = GPT(config)
    model.to_empty(device=device)
    model.init_weights()
    return model


def build_meta_model_for_depth(args: NanochatArguments, vocab_size: int, depth: int) -> GPT:
    """Build a depth-configured model on meta for counting-only paths."""
    base_dim = depth * args.aspect_ratio
    model_dim = ((base_dim + args.head_dim - 1) // args.head_dim) * args.head_dim
    num_heads = model_dim // args.head_dim
    config = GPTConfig(
        sequence_len=args.max_seq_len,
        vocab_size=vocab_size,
        n_layer=depth,
        n_head=num_heads,
        n_kv_head=num_heads,
        n_embd=model_dim,
        window_pattern=args.window_pattern,
    )
    with torch.device("meta"):
        return GPT(config)


def resolve_device(args: NanochatArguments, ddp_local_rank: int) -> tuple[str, torch.device]:
    if args.device_type == "":
        device_type = autodetect_device_type()
    else:
        device_type = args.device_type

    assert device_type in {"cuda", "cpu", "mps"}, f"Unsupported device_type: {device_type}"
    if device_type == "cuda":
        assert torch.cuda.is_available(), "CUDA requested but unavailable"
        if ddp_local_rank >= 0:
            torch.cuda.set_device(ddp_local_rank)
            device = torch.device("cuda", ddp_local_rank)
        else:
            device = torch.device("cuda")
    elif device_type == "mps":
        assert torch.backends.mps.is_available(), "MPS requested but unavailable"
        device = torch.device("mps")
    else:
        device = torch.device("cpu")
    return device_type, device


@contextmanager
def disable_fp8(model: torch.nn.Module):
    """
    Temporarily replace Float8 modules with nn.Linear for BF16 eval.
    No-op when FP8 layers are not present.
    """
    import torch.nn as nn

    fp8_locations = []
    for name, module in model.named_modules():
        if "Float8" in type(module).__name__:
            if "." in name:
                parent_name, attr_name = name.rsplit(".", 1)
                parent = model.get_submodule(parent_name)
            else:
                parent = model
                attr_name = name
            fp8_locations.append((parent, attr_name, module))

    if not fp8_locations:
        yield
        return

    for parent, attr_name, fp8_module in fp8_locations:
        linear = nn.Linear(
            fp8_module.in_features,
            fp8_module.out_features,
            bias=fp8_module.bias is not None,
            device=fp8_module.weight.device,
            dtype=fp8_module.weight.dtype,
        )
        linear.weight = fp8_module.weight
        if fp8_module.bias is not None:
            linear.bias = fp8_module.bias
        setattr(parent, attr_name, linear)
    try:
        yield
    finally:
        for parent, attr_name, fp8_module in fp8_locations:
            setattr(parent, attr_name, fp8_module)


class NanochatPackedIterableDataset(IterableDataset):
    """
    Thin HF-compatible wrapper over current nanochat BOS-bestfit dataloader.
    """

    def __init__(
        self,
        tokenizer,
        batch_size: int,
        seq_len: int,
        split: str,
        tokenizer_threads: int,
        tokenizer_batch_size: int,
        buffer_size: int,
        device: str = "cpu",
    ):
        super().__init__()
        self.tokenizer = tokenizer
        self.batch_size = batch_size
        self.seq_len = seq_len
        self.split = split
        self.tokenizer_threads = tokenizer_threads
        self.tokenizer_batch_size = tokenizer_batch_size
        self.buffer_size = buffer_size
        self.device = device
        self.last_state_dict = {"pq_idx": 0, "rg_idx": 0, "epoch": 1}

    def __iter__(self):
        loader = tokenizing_distributed_data_loader_with_state_bos_bestfit(
            self.tokenizer,
            self.batch_size,
            self.seq_len,
            split=self.split,
            tokenizer_threads=self.tokenizer_threads,
            tokenizer_batch_size=self.tokenizer_batch_size,
            device=self.device,
            buffer_size=self.buffer_size,
        )
        for input_ids, labels, state_dict in loader:
            self.last_state_dict = state_dict
            yield {"input_ids": input_ids, "labels": labels}


class NanochatHFTrainer(Trainer):
    """
    Trainer subclass that keeps nanochat optimizer semantics.
    """

    def __init__(self, *args, nano_args: NanochatArguments, batch_lr_scale: float, weight_decay_scaled: float, **kwargs):
        super().__init__(*args, **kwargs)
        self.nano_args = nano_args
        self.batch_lr_scale = batch_lr_scale
        self.weight_decay_scaled = weight_decay_scaled
        self.micro_step_count = 0

    def compute_loss(self, model, inputs, return_outputs=False, num_items_in_batch=None):
        del num_items_in_batch
        next_micro_step = self.micro_step_count + 1
        heartbeat_every = max(1, self.nano_args.heartbeat_micro_steps)
        accum_steps = max(1, self.args.gradient_accumulation_steps)
        if self.nano_args.micro_step_logs and next_micro_step % heartbeat_every == 0:
            accum_pos = next_micro_step % accum_steps
            if accum_pos == 0:
                accum_pos = accum_steps
            print0(
                f"[train] micro_step={next_micro_step} "
                f"accum={accum_pos}/{accum_steps} "
                f"opt_step={self.state.global_step}/{self.state.max_steps} "
                "status=start"
            )

        base_model = unwrap_model(model)
        device_type = base_model.get_device().type
        autocast_ctx = (
            torch.amp.autocast(device_type="cuda", dtype=torch.bfloat16)
            if device_type == "cuda"
            else nullcontext()
        )
        with autocast_ctx:
            loss = model(inputs["input_ids"], inputs["labels"])
        self.micro_step_count = next_micro_step
        if self.nano_args.micro_step_logs and self.micro_step_count % heartbeat_every == 0:
            micro_loss = loss.detach().item()
            print0(
                f"[train] micro_step={self.micro_step_count} "
                f"opt_step={self.state.global_step}/{self.state.max_steps} "
                f"loss={micro_loss:.6f}"
            )
        if return_outputs:
            return loss, {"loss": loss}
        return loss

    def create_optimizer(self):
        if self.optimizer is None:
            model = unwrap_model(self.model)
            self.optimizer = model.setup_optimizer(
                unembedding_lr=self.nano_args.unembedding_lr * self.batch_lr_scale,
                embedding_lr=self.nano_args.embedding_lr * self.batch_lr_scale,
                scalar_lr=self.nano_args.scalar_lr * self.batch_lr_scale,
                adam_betas=(self.nano_args.nano_adam_beta1, self.nano_args.nano_adam_beta2),
                matrix_lr=self.nano_args.matrix_lr * self.batch_lr_scale,
                weight_decay=self.weight_decay_scaled,
            )
            # Accelerate may call optimizer.step(closure); nanochat optimizers use step() with no closure.
            orig_step = self.optimizer.step

            def _step_compat(closure=None):
                del closure
                return orig_step()

            self.optimizer.step = _step_compat
        return self.optimizer

    def create_scheduler(self, num_training_steps: int, optimizer: Optional[torch.optim.Optimizer] = None):
        del num_training_steps
        if self.lr_scheduler is None:
            opt = optimizer if optimizer is not None else self.optimizer
            self.lr_scheduler = torch.optim.lr_scheduler.LambdaLR(opt, lr_lambda=lambda _: 1.0)
        return self.lr_scheduler

    def get_train_dataloader(self) -> DataLoader:
        if self.train_dataset is None:
            raise ValueError("Trainer requires train_dataset")
        return DataLoader(
            self.train_dataset,
            batch_size=None,  # dataset already yields micro-batches
            num_workers=self.args.dataloader_num_workers,
            pin_memory=self.args.dataloader_pin_memory,
            persistent_workers=self.args.dataloader_persistent_workers and self.args.dataloader_num_workers > 0,
        )


class NanochatOptimizerScheduleCallback(TrainerCallback):
    """Applies nanochat's LR/momentum/weight_decay schedules each optimizer step."""

    def __init__(self, args: NanochatArguments, num_iterations: int, weight_decay_scaled: float):
        self.args = args
        self.num_iterations = num_iterations
        self.weight_decay_scaled = weight_decay_scaled

    def _get_lr_multiplier(self, step: int) -> float:
        warmup_iters = round(self.args.lr_warmup_ratio * self.num_iterations)
        warmdown_iters = round(self.args.warmdown_ratio * self.num_iterations)
        if warmup_iters > 0 and step < warmup_iters:
            return (step + 1) / warmup_iters
        if warmdown_iters > 0 and step > self.num_iterations - warmdown_iters:
            progress = (self.num_iterations - step) / warmdown_iters
            return progress + (1 - progress) * self.args.final_lr_frac
        return 1.0

    @staticmethod
    def _get_muon_momentum(step: int) -> float:
        frac = min(step / 300, 1.0)
        return (1 - frac) * 0.85 + frac * 0.95

    def _get_weight_decay(self, step: int) -> float:
        return self.weight_decay_scaled * (1 - step / self.num_iterations)

    def on_pre_optimizer_step(self, args, state, control, **kwargs):
        del args, control
        optimizer = kwargs.get("optimizer")
        if optimizer is None:
            return
        step = state.global_step
        lrm = self._get_lr_multiplier(step)
        muon_momentum = self._get_muon_momentum(step)
        muon_weight_decay = self._get_weight_decay(step)
        for group in optimizer.param_groups:
            if "initial_lr" in group:
                group["lr"] = group["initial_lr"] * lrm
            if group.get("kind") == "muon":
                group["momentum"] = muon_momentum
                group["weight_decay"] = muon_weight_decay


class NanochatEvalCallback(TrainerCallback):
    """Runs validation BPB / CORE at configured steps and prints parseable lines."""

    def __init__(self, args: NanochatArguments, tokenizer, world_size: int, rank: int):
        self.args = args
        self.tokenizer = tokenizer
        self.world_size = world_size
        self.rank = rank
        self.eval_steps = max(
            1,
            self.args.eval_tokens // (self.args.device_batch_size * self.args.max_seq_len * self.world_size),
        )
        self.min_val_bpb = float("inf")
        self.last_val_bpb: Optional[float] = None
        self.last_core_score: Optional[float] = None
        self._token_bytes: dict[str, torch.Tensor] = {}

    def _maybe_eval_bpb(self, step: int, max_steps: int, model: torch.nn.Module):
        if self.args.eval_every <= 0:
            return
        # Skip expensive step-0 validation so training metrics appear immediately.
        if not (step == max_steps or (step > 0 and step % self.args.eval_every == 0)):
            return

        model = unwrap_model(model)
        model_device = model.get_device()
        loader_device = "cuda" if model_device.type == "cuda" else "cpu"
        if loader_device not in self._token_bytes:
            self._token_bytes[loader_device] = get_token_bytes(device=loader_device)
        token_bytes = self._token_bytes[loader_device]

        val_loader = tokenizing_distributed_data_loader_bos_bestfit(
            self.tokenizer,
            self.args.device_batch_size,
            self.args.max_seq_len,
            split="val",
            tokenizer_threads=self.args.tokenizer_threads,
            tokenizer_batch_size=self.args.tokenizer_batch_size,
            device=loader_device,
            buffer_size=self.args.buffer_size,
        )

        autocast_ctx = (
            torch.amp.autocast(device_type="cuda", dtype=torch.bfloat16)
            if loader_device == "cuda"
            else nullcontext()
        )

        model.eval()
        with disable_fp8(model), autocast_ctx:
            val_bpb = evaluate_bpb(model, val_loader, self.eval_steps, token_bytes)
        model.train()

        self.last_val_bpb = val_bpb
        self.min_val_bpb = min(self.min_val_bpb, val_bpb)
        print0(f"Step {step:05d} | Validation bpb: {val_bpb:.6f}")

    def _maybe_eval_core(self, step: int, max_steps: int, model: torch.nn.Module):
        if self.args.core_metric_every <= 0:
            return
        if not (step == max_steps or (step > 0 and step % self.args.core_metric_every == 0)):
            return
        if self.rank != 0:
            return

        model = unwrap_model(model)
        model_device = model.get_device()
        eval_device = "cuda" if model_device.type == "cuda" else "cpu"
        autocast_ctx = (
            torch.amp.autocast(device_type="cuda", dtype=torch.bfloat16)
            if eval_device == "cuda"
            else nullcontext()
        )

        model.eval()
        with disable_fp8(model), autocast_ctx:
            results = evaluate_core(
                model,
                self.tokenizer,
                eval_device,
                max_per_task=self.args.core_metric_max_per_task,
            )
        model.train()

        self.last_core_score = float(results["core_metric"])
        print0(f"Step {step:05d} | CORE metric: {self.last_core_score:.4f}")

    def on_train_begin(self, args, state, control, **kwargs):
        del args, control
        model = kwargs["model"]
        step = state.global_step
        max_steps = state.max_steps
        self._maybe_eval_bpb(step, max_steps, model)
        self._maybe_eval_core(step, max_steps, model)

    def on_step_end(self, args, state, control, **kwargs):
        del args, control
        model = kwargs["model"]
        step = state.global_step
        max_steps = state.max_steps
        self._maybe_eval_bpb(step, max_steps, model)
        self._maybe_eval_core(step, max_steps, model)


class NanochatHeartbeatCallback(TrainerCallback):
    """Print lightweight progress during gradient accumulation."""

    def __init__(self, grad_accum_steps: int, heartbeat_micro_steps: int, eta_skip_steps: int, eta_window: int):
        self.grad_accum_steps = max(1, grad_accum_steps)
        self.heartbeat_micro_steps = max(1, heartbeat_micro_steps)
        self.micro_steps = 0
        self.eta_skip_steps = max(0, eta_skip_steps)
        self.step_durations = deque(maxlen=max(1, eta_window))
        self.last_step_wall_time: Optional[float] = None

    @staticmethod
    def _format_duration(total_seconds: float) -> str:
        total_seconds = max(0, int(total_seconds))
        hours, rem = divmod(total_seconds, 3600)
        minutes, seconds = divmod(rem, 60)
        if hours > 0:
            return f"{hours}h{minutes:02d}m{seconds:02d}s"
        if minutes > 0:
            return f"{minutes}m{seconds:02d}s"
        return f"{seconds}s"

    def on_substep_end(self, args, state, control, **kwargs):
        del args, state, control, kwargs
        self.micro_steps += 1

    def on_train_begin(self, args, state, control, **kwargs):
        del args, state, control, kwargs
        self.last_step_wall_time = time.time()

    def on_step_end(self, args, state, control, **kwargs):
        del args, control, kwargs
        now = time.time()
        if self.last_step_wall_time is None:
            self.last_step_wall_time = now
        step_time = now - self.last_step_wall_time
        self.last_step_wall_time = now

        eta_suffix = f"eta=warming_up(skip_first={self.eta_skip_steps})"
        if state.global_step > self.eta_skip_steps:
            self.step_durations.append(step_time)
            if len(self.step_durations) > 0:
                avg_step_time = sum(self.step_durations) / len(self.step_durations)
                remaining_steps = max(0, state.max_steps - state.global_step)
                eta_seconds = remaining_steps * avg_step_time
                eta_suffix = (
                    f"eta={self._format_duration(eta_seconds)} "
                    f"step_time={step_time:.2f}s "
                    f"avg_step={avg_step_time:.2f}s"
                )

        print0(f"[train] completed optimizer step {state.global_step}/{state.max_steps} | {eta_suffix}")


class NanochatPulseCallback(TrainerCallback):
    """Emit time-based progress updates even while a long micro-step is running."""

    def __init__(self, interval_seconds: int):
        self.interval_seconds = max(1, interval_seconds)
        self._stop_event = threading.Event()
        self._thread: Optional[threading.Thread] = None
        self._start_time = 0.0
        self._state = None

    def _pulse_loop(self):
        while not self._stop_event.wait(self.interval_seconds):
            if self._state is None:
                continue
            elapsed = int(time.time() - self._start_time)
            msg = f"[pulse] elapsed={elapsed}s opt_step={self._state.global_step}/{self._state.max_steps}"
            if self._state.log_history:
                latest = self._state.log_history[-1]
                if "loss" in latest:
                    msg += f" last_loss={latest['loss']}"
            print0(msg)

    def on_train_begin(self, args, state, control, **kwargs):
        del args, control, kwargs
        self._state = state
        self._start_time = time.time()
        self._stop_event.clear()
        self._thread = threading.Thread(target=self._pulse_loop, daemon=True)
        self._thread.start()
        print0(f"[pulse] started (every {self.interval_seconds}s)")

    def on_train_end(self, args, state, control, **kwargs):
        del args, state, control, kwargs
        self._stop_event.set()
        if self._thread is not None:
            self._thread.join(timeout=1.0)


def maybe_enable_fp8(model: GPT, args: NanochatArguments, device_type: str):
    if not args.fp8:
        return
    if device_type != "cuda":
        print0("Warning: FP8 training requires CUDA, ignoring --fp8")
        return

    from nanochat.fp8 import Float8LinearConfig, convert_to_float8_training

    import torch.nn as nn

    def fp8_module_filter(mod: nn.Module, fqn: str) -> bool:
        del fqn
        if not isinstance(mod, nn.Linear):
            return False
        if mod.in_features % 16 != 0 or mod.out_features % 16 != 0:
            return False
        if min(mod.in_features, mod.out_features) < 128:
            return False
        return True

    fp8_config = Float8LinearConfig.from_recipe_name(args.fp8_recipe)
    num_linear = sum(1 for m in model.modules() if isinstance(m, nn.Linear))
    convert_to_float8_training(model, config=fp8_config, module_filter_fn=fp8_module_filter)
    num_fp8 = sum(1 for m in model.modules() if "Float8" in type(m).__name__)
    print0(
        f"FP8 training enabled ({args.fp8_recipe}) - converted {num_fp8}/{num_linear} linear layers"
    )


def main():
    print_banner()

    parser = HfArgumentParser((NanochatArguments, TrainingArguments))
    nano_args, training_args = parser.parse_args_into_dataclasses()

    ddp, ddp_rank, ddp_local_rank, ddp_world_size = get_dist_info()
    master_process = ddp_rank == 0

    # Device and seed
    if training_args.use_cpu:
        nano_args.device_type = "cpu"
    device_type, init_device = resolve_device(nano_args, ddp_local_rank if ddp else -1)
    if device_type == "cuda" and not training_args.bf16 and not training_args.fp16:
        training_args.bf16 = True
    if device_type == "cpu":
        training_args.use_cpu = True
        training_args.bf16 = False
        training_args.fp16 = False
    set_seed(training_args.seed)

    if device_type == "cuda":
        gpu_device_name = torch.cuda.get_device_name(init_device)
        gpu_peak_flops = get_peak_flops(gpu_device_name)
        print0(f"GPU: {gpu_device_name} | Peak FLOPS (BF16): {gpu_peak_flops:.2e}")
    else:
        gpu_peak_flops = float("inf")
        del gpu_peak_flops

    # Flash attention status
    if HAS_FA3:
        print0("Using Flash Attention 3")
    else:
        print0("WARNING: Flash Attention 3 not available, using PyTorch fallback")
        if HAS_FLEX_ATTN and HAS_COMPILED_FLEX_ATTN:
            print0("Using torch.compile(flex_attention) fused fallback")
        if nano_args.window_pattern != "L" and not HAS_FLEX_ATTN:
            print0("WARNING: flex_attention not available for sliding windows")

    tokenizer = get_tokenizer()
    vocab_size = tokenizer.get_vocab_size()
    print0(f"Vocab size: {vocab_size:,}")

    model = build_model_for_depth(nano_args, vocab_size, nano_args.depth, init_device)
    maybe_enable_fp8(model, nano_args, device_type)
    if not hasattr(model.config, "to_dict"):
        model.config.to_dict = lambda: asdict(model.config)

    model_config_kwargs = asdict(model.config)
    print0(f"Model config:\n{json.dumps(model_config_kwargs, indent=2)}")

    # Scaling-law math (same logic as scripts/base_train.py)
    param_counts = model.num_scaling_params()
    for key, value in param_counts.items():
        print0(f"{key:24s}: {value:,}")
    num_params = param_counts["total"]
    num_flops_per_token = model.estimate_flops()
    num_scaling_params = get_scaling_params(model)
    print0(f"Number of parameters: {num_params:,} (scaling: {num_scaling_params:,})")
    print0(f"Estimated FLOPs per token: {num_flops_per_token:e}")

    target_tokens = int(nano_args.target_param_data_ratio * num_scaling_params)
    d12_ref = build_meta_model_for_depth(nano_args, vocab_size, 12)
    d_ref = nano_args.target_param_data_ratio * get_scaling_params(d12_ref)
    b_ref = 2**19

    total_batch_size = nano_args.total_batch_size
    if total_batch_size == -1:
        batch_size_ratio = target_tokens / d_ref
        predicted_batch_size = b_ref * batch_size_ratio ** 0.383
        total_batch_size = 2 ** round(math.log2(predicted_batch_size))
        print0(f"Auto-computed optimal batch size: {total_batch_size:,} tokens")

    batch_ratio = total_batch_size / b_ref
    batch_lr_scale = batch_ratio ** 0.5 if batch_ratio != 1.0 else 1.0
    if batch_ratio != 1.0:
        print0(f"Scaling LRs by {batch_lr_scale:.4f} for batch size {total_batch_size:,} (reference: {b_ref:,})")

    weight_decay_scaled = nano_args.muon_weight_decay * math.sqrt(total_batch_size / b_ref) * (d_ref / target_tokens)
    if weight_decay_scaled != nano_args.muon_weight_decay:
        print0(
            f"Scaling weight decay from {nano_args.muon_weight_decay:.6f} to {weight_decay_scaled:.6f} for depth {nano_args.depth}"
        )

    assert nano_args.num_iterations > 0 or nano_args.target_param_data_ratio > 0 or nano_args.target_flops > 0
    if nano_args.num_iterations > 0:
        num_iterations = nano_args.num_iterations
        print0(f"Using user-provided number of iterations: {num_iterations:,}")
    elif nano_args.target_flops > 0:
        num_iterations = round(nano_args.target_flops / (num_flops_per_token * total_batch_size))
        print0(f"Calculated number of iterations from target FLOPs: {num_iterations:,}")
    else:
        num_iterations = target_tokens // total_batch_size
        print0(f"Calculated number of iterations from target data:param ratio: {num_iterations:,}")

    total_tokens = total_batch_size * num_iterations
    print0(f"Total number of training tokens: {total_tokens:,}")
    print0(f"Tokens : Scaling params ratio: {total_tokens / num_scaling_params:.2f}")
    print0(f"Total training FLOPs estimate: {num_flops_per_token * total_tokens:e}")

    # Accumulation schedule
    tokens_per_fwdbwd = nano_args.device_batch_size * nano_args.max_seq_len
    world_tokens_per_fwdbwd = tokens_per_fwdbwd * ddp_world_size
    assert (
        total_batch_size % world_tokens_per_fwdbwd == 0
    ), f"total_batch_size={total_batch_size} must divide world micro-batch={world_tokens_per_fwdbwd}"
    grad_accum_steps = total_batch_size // world_tokens_per_fwdbwd
    print0(f"Tokens / micro-batch / rank: {nano_args.device_batch_size} x {nano_args.max_seq_len} = {tokens_per_fwdbwd:,}")
    print0(f"Tokens / micro-batch: {world_tokens_per_fwdbwd:,}")
    print0(f"Total batch size {total_batch_size:,} => gradient accumulation steps: {grad_accum_steps}")

    # HF conventions: training arguments + output dir layout
    base_dir = get_base_dir()
    output_tag = nano_args.model_tag if nano_args.model_tag else f"d{nano_args.depth}"
    if training_args.output_dir == "trainer_output":
        training_args.output_dir = os.path.join(base_dir, "hf_base_checkpoints", output_tag)
    os.makedirs(training_args.output_dir, exist_ok=True)

    training_args.per_device_train_batch_size = nano_args.device_batch_size
    training_args.per_device_eval_batch_size = nano_args.device_batch_size
    training_args.gradient_accumulation_steps = grad_accum_steps
    training_args.max_steps = num_iterations
    training_args.num_train_epochs = 1
    training_args.do_train = True
    training_args.remove_unused_columns = False
    training_args.eval_strategy = "no"
    training_args.do_eval = False
    training_args.dataloader_num_workers = 0
    training_args.dataloader_pin_memory = False
    training_args.disable_tqdm = True
    if training_args.logging_steps <= 0:
        training_args.logging_steps = 100
    if training_args.log_level == "passive":
        training_args.log_level = "info"
    if training_args.ddp_find_unused_parameters is None:
        training_args.ddp_find_unused_parameters = False

    if nano_args.save_every > 0:
        training_args.save_strategy = "steps"
        training_args.save_steps = nano_args.save_every
    else:
        training_args.save_strategy = "steps"
        training_args.save_steps = num_iterations
    if training_args.save_total_limit is None:
        training_args.save_total_limit = 1

    if nano_args.run == "dummy":
        training_args.report_to = []
        training_args.run_name = None
    else:
        os.environ.setdefault("WANDB_PROJECT", "nanochat")
        training_args.report_to = ["wandb"]
        training_args.run_name = nano_args.run

    if master_process:
        print0("HF TrainingArguments (final):")
        print0(json.dumps(training_args.to_dict(), indent=2, default=str))

    train_dataset = NanochatPackedIterableDataset(
        tokenizer=tokenizer,
        batch_size=nano_args.device_batch_size,
        seq_len=nano_args.max_seq_len,
        split="train",
        tokenizer_threads=nano_args.tokenizer_threads,
        tokenizer_batch_size=nano_args.tokenizer_batch_size,
        buffer_size=nano_args.buffer_size,
        device="cuda" if device_type == "cuda" else "cpu",
    )

    trainer = NanochatHFTrainer(
        model=model,
        args=training_args,
        train_dataset=train_dataset,
        nano_args=nano_args,
        batch_lr_scale=batch_lr_scale,
        weight_decay_scaled=weight_decay_scaled,
    )

    trainer.add_callback(NanochatOptimizerScheduleCallback(nano_args, num_iterations, weight_decay_scaled))
    eval_callback = NanochatEvalCallback(nano_args, tokenizer, ddp_world_size, ddp_rank)
    trainer.add_callback(eval_callback)
    trainer.add_callback(
        NanochatHeartbeatCallback(
            grad_accum_steps,
            nano_args.heartbeat_micro_steps,
            nano_args.eta_skip_steps,
            nano_args.eta_window,
        )
    )

    print0("[train] starting Trainer loop")
    stop_pulse = threading.Event()

    def pulse_loop():
        t0 = time.time()
        while not stop_pulse.wait(max(1, nano_args.heartbeat_seconds)):
            elapsed = int(time.time() - t0)
            msg = f"[pulse] elapsed={elapsed}s opt_step={trainer.state.global_step}/{trainer.state.max_steps}"
            if trainer.state.log_history:
                latest = trainer.state.log_history[-1]
                if "loss" in latest:
                    msg += f" last_loss={latest['loss']}"
            print0(msg)

    pulse_thread = threading.Thread(target=pulse_loop, daemon=True)
    pulse_thread.start()
    try:
        train_result = trainer.train(resume_from_checkpoint=training_args.resume_from_checkpoint)
    finally:
        stop_pulse.set()
        pulse_thread.join(timeout=1.0)
    trainer.save_state()
    trainer.save_model(training_args.output_dir)

    if device_type == "cuda":
        peak_mem_mib = torch.cuda.max_memory_allocated() / 1024 / 1024
        print0(f"Peak memory usage: {peak_mem_mib:.2f}MiB")
    runtime_sec = float(train_result.metrics.get("train_runtime", 0.0))
    print0(f"Total training time: {runtime_sec / 60:.2f}m")
    if eval_callback.last_val_bpb is not None:
        print0(f"Minimum validation bpb: {eval_callback.min_val_bpb:.6f}")
        print0(f"Final validation bpb: {eval_callback.last_val_bpb:.6f}")
    if eval_callback.last_core_score is not None:
        print0(f"Final CORE metric: {eval_callback.last_core_score:.4f}")

    # Optional report section for consistency with existing scripts.
    from nanochat.report import get_report

    get_report().log(
        section="HF Base model training",
        data=[
            {
                **asdict(nano_args),
                "training_args.output_dir": training_args.output_dir,
                "training_args.max_steps": training_args.max_steps,
                "training_args.gradient_accumulation_steps": training_args.gradient_accumulation_steps,
            },
            {
                "Number of parameters": num_params,
                "Number of FLOPs per token": f"{num_flops_per_token:e}",
                "Calculated number of iterations": num_iterations,
                "Number of training tokens": total_tokens,
                "Tokens : Scaling params ratio": total_tokens / num_scaling_params,
                "DDP world size": ddp_world_size,
            },
            {
                "Minimum validation bpb": eval_callback.min_val_bpb if eval_callback.last_val_bpb is not None else None,
                "Final validation bpb": eval_callback.last_val_bpb,
                "CORE metric estimate": eval_callback.last_core_score,
                "Total training time": f"{runtime_sec / 60:.2f}m",
            },
        ],
    )

    compute_cleanup()


if __name__ == "__main__":
    main()
