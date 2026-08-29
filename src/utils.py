"""
utils.py
========
Utilities for the stock price prediction project.
Includes reproducibility seeds, logging system, model checkpoint
management, parameter counting, model summary, and early stopping
(EarlyStopping) class.
"""

from __future__ import annotations

import copy
import logging
import os
import random
import sys
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn as nn


# ---------------------------------------------------------------------------
# Reproducibility Seed
# ---------------------------------------------------------------------------
def set_seed(seed: int = 42) -> None:
    """
    Ties random number generators to a fixed seed value to ensure
    reproducibility of experiments.

    Parameters
    ----------
    seed : int, default=42
        The randomness seed to be used for all libraries.

    Examples
    --------
    >>> set_seed(42)
    """
    # 1. Python built-in random module
    random.seed(seed)

    # 2. Python hash seed (determinism for dictionary/set orderings)
    os.environ["PYTHONHASHSEED"] = str(seed)

    # 3. NumPy random number generator
    np.random.seed(seed)

    # 4. PyTorch CPU seed
    torch.manual_seed(seed)

    # 5. PyTorch CUDA seeds (if GPU is available)
    if torch.cuda.is_available():
        torch.cuda.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)
        # Make CuDNN operations deterministic (with a slight performance sacrifice)
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False

    # 6. Apple Silicon MPS seed (if available)
    if (
        hasattr(torch.backends, "mps")
        and torch.backends.mps.is_available()
        and hasattr(torch, "mps")
        and hasattr(torch.mps, "manual_seed")
    ):
        torch.mps.manual_seed(seed)


# ---------------------------------------------------------------------------
# Logging Setup
# ---------------------------------------------------------------------------
def setup_logger(
    name: str = "stock_prediction",
    log_file: str | Path | None = None,
    level: int = logging.INFO,
) -> logging.Logger:
    """
    Creates and returns a configured logging.Logger object that outputs
    to the console and optionally to a log file.

    Parameters
    ----------
    name : str, default='stock_prediction'
        The unique identifier name of the logger.
    log_file : str, Path, or None, default=None
        The file path where logs will be written. If not specified, writes only to the console.
    level : int, default=logging.INFO
        Logging level (logging.DEBUG, logging.INFO, logging.WARNING, etc.).

    Returns
    -------
    logging.Logger
        Configured and ready-to-use Logger object.

    Examples
    --------
    >>> logger = setup_logger("train_logger", log_file="results/train.log")
    >>> logger.info("Training started.")
    """
    logger = logging.getLogger(name)
    logger.setLevel(level)
    logger.propagate = False  # Prevent duplicate logging to parent loggers

    # Clear handlers if the logger was called before to prevent duplicates
    if logger.hasHandlers():
        logger.handlers.clear()

    # Log format: [Time] [Level] [LoggerName]: Message
    formatter = logging.Formatter(
        fmt="[%(asctime)s] [%(levelname)-8s] [%(name)s]: %(message)s",
        datefmt="%Y-%m-%d %H:%M:%S",
    )

    # Console handler (Console StreamHandler)
    console_handler = logging.StreamHandler(sys.stdout)
    console_handler.setLevel(level)
    console_handler.setFormatter(formatter)
    logger.addHandler(console_handler)

    # File handler (FileHandler) - add if specified
    if log_file is not None:
        log_path = Path(log_file)
        log_path.parent.mkdir(parents=True, exist_ok=True)
        file_handler = logging.FileHandler(log_path, encoding="utf-8")
        file_handler.setLevel(level)
        file_handler.setFormatter(formatter)
        logger.addHandler(file_handler)

    return logger


# ---------------------------------------------------------------------------
# Checkpoint Save / Load
# ---------------------------------------------------------------------------
def save_checkpoint(
    model: nn.Module,
    optimizer: torch.optim.Optimizer | None,
    epoch: int,
    val_loss: float,
    path: str | Path,
    **kwargs: Any,
) -> None:
    """
    Saves model weights, optimizer state, epoch information, and validation loss
    to the specified file path as a PyTorch checkpoint dictionary.

    Parameters
    ----------
    model : nn.Module
        PyTorch model whose weights will be saved.
    optimizer : torch.optim.Optimizer or None
        Optimizer whose state (momentum, etc.) will be saved.
    epoch : int
        Current training epoch number.
    val_loss : float
        Validation loss at this checkpoint.
    path : str or Path
        File path where the checkpoint will be saved (.pt or .pth).
    **kwargs : Any
        Additional metadata that can be added to the checkpoint (e.g. scaler, config).

    Examples
    --------
    >>> save_checkpoint(model, optimizer, epoch=10, val_loss=0.0125, path="checkpoints/best.pt")
    """
    checkpoint_path = Path(path)
    checkpoint_path.parent.mkdir(parents=True, exist_ok=True)

    checkpoint: dict[str, Any] = {
        "epoch": epoch,
        "model_state_dict": model.state_dict(),
        "optimizer_state_dict": optimizer.state_dict() if optimizer is not None else None,
        "val_loss": float(val_loss),
        **kwargs,
    }

    torch.save(checkpoint, checkpoint_path)


def load_checkpoint(
    model: nn.Module,
    optimizer: torch.optim.Optimizer | None,
    path: str | Path,
    device: torch.device | str | None = None,
) -> dict[str, Any]:
    """
    Loads model and optimizer weights from a checkpoint on disk
    and returns the checkpoint dictionary.

    Parameters
    ----------
    model : nn.Module
        Model object to which weights will be transferred.
    optimizer : torch.optim.Optimizer or None
        Optimizer object to which the state will be transferred. If None, optimizer is not loaded.
    path : str or Path
        Path to the checkpoint file to be loaded.
    device : torch.device, str, or None, default=None
        Target device to which tensors will be mapped (e.g. 'cpu', 'cuda', 'mps').

    Returns
    -------
    dict[str, Any]
        Dictionary containing all keys in the checkpoint.

    Raises
    ------
    FileNotFoundError
        If the checkpoint file does not exist at the specified path.

    Examples
    --------
    >>> ckpt = load_checkpoint(model, optimizer, path="checkpoints/best.pt", device="cpu")
    >>> print(f"Loaded epoch: {ckpt['epoch']}, Val Loss: {ckpt['val_loss']:.4f}")
    """
    checkpoint_path = Path(path)
    if not checkpoint_path.is_file():
        raise FileNotFoundError(f"Checkpoint file not found: {checkpoint_path}")

    # Load file mapping to specified device
    checkpoint = torch.load(checkpoint_path, map_location=device)

    # Load model state dictionary (state_dict)
    if isinstance(checkpoint, dict) and "model_state_dict" in checkpoint:
        model.load_state_dict(checkpoint["model_state_dict"])
    elif isinstance(checkpoint, dict):
        model.load_state_dict(checkpoint)
    else:
        raise ValueError("Loaded file is not a valid model state_dict or checkpoint dictionary.")

    # Load optimizer state dictionary (if it exists and optimizer is provided)
    if (
        optimizer is not None
        and isinstance(checkpoint, dict)
        and checkpoint.get("optimizer_state_dict") is not None
    ):
        optimizer.load_state_dict(checkpoint["optimizer_state_dict"])

    return checkpoint


# ---------------------------------------------------------------------------
# Parameter Counting
# ---------------------------------------------------------------------------
def count_parameters(model: nn.Module, only_trainable: bool = True) -> int:
    """
    Counts the total or only trainable number of parameters in a PyTorch model.

    Parameters
    ----------
    model : nn.Module
        Model whose parameters will be counted.
    only_trainable : bool, default=True
        If True, only parameters with `requires_grad=True` are counted.
        If False, all parameters including frozen ones are counted.

    Returns
    -------
    int
        Total parameter count.

    Examples
    --------
    >>> num_params = count_parameters(model)
    >>> print(f"Number of trainable parameters: {num_params:,}")
    """
    if only_trainable:
        return sum(p.numel() for p in model.parameters() if p.requires_grad)
    return sum(p.numel() for p in model.parameters())


# ---------------------------------------------------------------------------
# Model Summary
# ---------------------------------------------------------------------------
def model_summary(
    model: nn.Module,
    input_shape: tuple[int, ...] | None = None,
) -> str:
    """
    Generates a formatted summary table showing sub-layers, parameter counts,
    trainability status, and total size of a PyTorch model.

    Parameters
    ----------
    model : nn.Module
        PyTorch model to be summarized.
    input_shape : tuple of int or None, default=None
        The input tensor shape of the model (e.g. (batch_size, lookback, input_dim)).
        If specified, a forward pass is simulated to display the output shape.

    Returns
    -------
    str
        Formatted model summary table text.

    Examples
    --------
    >>> summary = model_summary(lstm_model, input_shape=(64, 20, 1))
    >>> print(summary)
    """
    line_width = 80
    lines: list[str] = []
    lines.append("=" * line_width)
    lines.append(f"Model Summary: {model.__class__.__name__}")
    lines.append("=" * line_width)
    lines.append(
        f"{'Layer / Module (Type)':<34} {'Param #':>14} {'Trainable':>14} {'Share (%)':>12}"
    )
    lines.append("-" * line_width)

    total_params = count_parameters(model, only_trainable=False)
    trainable_params = count_parameters(model, only_trainable=True)
    non_trainable_params = total_params - trainable_params

    # Scan sub-layers
    named_children = list(model.named_children())
    if named_children:
        for name, module in named_children:
            layer_params = sum(p.numel() for p in module.parameters())
            is_trainable = (
                any(p.requires_grad for p in module.parameters())
                if layer_params > 0
                else False
            )
            pct = (layer_params / total_params * 100.0) if total_params > 0 else 0.0
            layer_label = f"{name} ({module.__class__.__name__})"
            lines.append(
                f"{layer_label:<34} {layer_params:>14,d} {str(is_trainable):>14} {pct:>11.2f}%"
            )
    else:
        # Simple module with no direct layers
        pct = 100.0 if total_params > 0 else 0.0
        lines.append(
            f"{model.__class__.__name__:<34} {total_params:>14,d} {str(trainable_params > 0):>14} {pct:>11.2f}%"
        )

    lines.append("=" * line_width)

    # Optional input and output shape verification
    if input_shape is not None:
        try:
            # Find the device and data type where the model parameter is located
            param = next(model.parameters(), None)
            device = param.device if param is not None else torch.device("cpu")
            dtype = param.dtype if param is not None else torch.float32

            dummy_input = torch.zeros(input_shape, device=device, dtype=dtype)
            original_mode = model.training
            model.eval()
            with torch.no_grad():
                dummy_output = model(dummy_input)
            model.train(original_mode)

            lines.append(f"Input Shape                  : {tuple(input_shape)}")
            if isinstance(dummy_output, torch.Tensor):
                lines.append(f"Output Shape                 : {tuple(dummy_output.shape)}")
            elif isinstance(dummy_output, (list, tuple)) and len(dummy_output) > 0 and isinstance(dummy_output[0], torch.Tensor):
                lines.append(f"Output Shape                 : {tuple(dummy_output[0].shape)}")
            lines.append("-" * line_width)
        except Exception as e:
            lines.append(f"Input Shape                  : {tuple(input_shape)}")
            lines.append(f"Output Shape                 : [Forward pass error: {e}]")
            lines.append("-" * line_width)

    # Model size calculation (Parameters + Buffers, in MB)
    param_size_bytes = sum(p.numel() * p.element_size() for p in model.parameters())
    buffer_size_bytes = sum(b.numel() * b.element_size() for b in model.buffers())
    total_size_mb = (param_size_bytes + buffer_size_bytes) / (1024 ** 2)

    lines.append(f"Total Parameters             : {total_params:,d}")
    lines.append(f"Trainable Parameters         : {trainable_params:,d}")
    lines.append(f"Frozen Parameters            : {non_trainable_params:,d}")
    lines.append(f"Estimated Memory Size (MB)   : {total_size_mb:.4f} MB")
    lines.append("=" * line_width)

    return "\n".join(lines)


# ---------------------------------------------------------------------------
# Early Stopping
# ---------------------------------------------------------------------------
class EarlyStopping:
    """
    Class that early stops training when validation loss does not improve for a
    given patience period and saves the best model weights.

    Parameters
    ----------
    patience : int, default=15
        Maximum number of epochs to wait for an improvement before stopping the training.
    min_delta : float, default=0.0
        Minimum absolute change required to qualify as an improvement.
    restore_best : bool, default=True
        Whether to automatically restore the best model weights when early stopping
        occurs.
    mode : str, default='min'
        'min' (decrease is targeted for loss functions) or
        'max' (increase is targeted for metrics like accuracy).
    verbose : bool, default=False
        Whether to print a log to the console on every improvement or stop decision.

    Attributes
    ----------
    patience : int
        Patience period.
    min_delta : float
        Minimum improvement threshold.
    restore_best : bool
        Flag to restore the best weights.
    mode : str
        Optimization direction ('min' or 'max').
    counter : int
        Number of consecutive epochs with no improvement.
    best_loss : float
        Best validation loss / score observed so far.
    early_stop : bool
        Flag indicating whether early stopping has been triggered.
    best_state_dict : dict[str, torch.Tensor] or None
        Copy of the model weights at the best epoch.

    Examples
    --------
    >>> early_stopper = EarlyStopping(patience=10, restore_best=True)
    >>> for epoch in range(100):
    ...     train_loss = train_epoch(...)
    ...     val_loss = eval_epoch(...)
    ...     if early_stopper(val_loss, model):
    ...         print(f"Early stopped at epoch: {epoch}")
    ...         break
    """

    def __init__(
        self,
        patience: int = 15,
        min_delta: float = 0.0,
        restore_best: bool = True,
        mode: str = "min",
        verbose: bool = False,
    ) -> None:
        if patience <= 0:
            raise ValueError(f"patience value must be positive, received: {patience}")
        if min_delta < 0.0:
            raise ValueError(f"min_delta cannot be less than zero, received: {min_delta}")
        if mode not in ("min", "max"):
            raise ValueError(f"mode parameter must be 'min' or 'max', received: '{mode}'")

        self.patience: int = patience
        self.min_delta: float = min_delta
        self.restore_best: bool = restore_best
        self.mode: str = mode
        self.verbose: bool = verbose

        # Internal state variables
        self.counter: int = 0
        self.best_loss: float = float("inf") if mode == "min" else float("-inf")
        self.early_stop: bool = False
        self.best_state_dict: dict[str, torch.Tensor] | None = None

    def __call__(self, val_loss: float, model: nn.Module) -> bool:
        """
        Evaluates the validation score at the end of each epoch and returns the stop decision.

        Parameters
        ----------
        val_loss : float
            Validation loss or target metric at the current epoch.
        model : nn.Module
            PyTorch model whose weights will be stored in the best case.

        Returns
        -------
        bool
            True if training should be terminated, False otherwise.
        """
        # Standardizing the score (in min mode small loss = large score)
        score = -val_loss if self.mode == "min" else val_loss
        current_best = -self.best_loss if self.mode == "min" else self.best_loss

        # Is there an improvement?
        if score > current_best + self.min_delta:
            # New best score found
            self.best_loss = val_loss
            # Take a deep copy of model weights (as CPU tensor)
            self.best_state_dict = {
                k: v.cpu().clone().detach() for k, v in model.state_dict().items()
            }
            self.counter = 0
            if self.verbose:
                print(
                    f"[EarlyStopping] Best val_loss updated: {val_loss:.6f}. "
                    f"Model weights saved."
                )
        else:
            # No improvement, increment counter by 1
            self.counter += 1
            if self.verbose:
                print(
                    f"[EarlyStopping] No improvement. Counter: {self.counter}/{self.patience}. "
                    f"(Best: {self.best_loss:.6f}, Current: {val_loss:.6f})"
                )

            # Stop if patience limit is exceeded
            if self.counter >= self.patience:
                self.early_stop = True
                if self.restore_best and self.best_state_dict is not None:
                    # Restore best weights to the model
                    model.load_state_dict(self.best_state_dict)
                    if self.verbose:
                        print(
                            f"[EarlyStopping] Early stopping triggered! "
                            f"Best weights (val_loss={self.best_loss:.6f}) restored."
                        )
                return True

        return False

    def restore(self, model: nn.Module) -> None:
        """
        Manually restores the saved best model weights to the model.

        Parameters
        ----------
        model : nn.Module
            Target model to which weights will be transferred.
        """
        if self.best_state_dict is not None:
            model.load_state_dict(self.best_state_dict)
            if self.verbose:
                print(f"[EarlyStopping] Best model weights loaded (val_loss={self.best_loss:.6f}).")


# ---------------------------------------------------------------------------
# Direct run test
# ---------------------------------------------------------------------------
if __name__ == "__main__":
    print("=== Starting utils.py Tests ===")

    # 1. Seed test
    set_seed(42)
    print("✓ set_seed successfully executed.")

    # 2. Logger test
    logger = setup_logger("test_logger")
    logger.info("✓ setup_logger successfully configured.")

    # 3. Model Summary and Parameter Counting test (With a simple model)
    class SimpleToyModel(nn.Module):
        def __init__(self):
            super().__init__()
            self.lstm = nn.LSTM(input_size=1, hidden_size=32, num_layers=2, batch_first=True)
            self.fc = nn.Linear(32, 1)

        def forward(self, x):
            out, _ = self.lstm(x)
            return self.fc(out[:, -1, :])

    toy_model = SimpleToyModel()
    num_params = count_parameters(toy_model)
    print(f"✓ count_parameters: {num_params:,} parameters")

    summary_text = model_summary(toy_model, input_shape=(16, 20, 1))
    print(summary_text)

    # 4. Checkpoint test
    opt = torch.optim.Adam(toy_model.parameters(), lr=0.001)
    test_ckpt_path = Path(__file__).resolve().parent.parent / "results" / "test_ckpt.pt"
    save_checkpoint(toy_model, opt, epoch=5, val_loss=0.0456, path=test_ckpt_path)
    print(f"✓ save_checkpoint: {test_ckpt_path} saved.")

    loaded_ckpt = load_checkpoint(toy_model, opt, path=test_ckpt_path)
    print(f"✓ load_checkpoint: epoch={loaded_ckpt['epoch']}, val_loss={loaded_ckpt['val_loss']}")
    if test_ckpt_path.exists():
        test_ckpt_path.unlink()  # Clean up test file

    # 5. EarlyStopping test
    early_stopping = EarlyStopping(patience=3, verbose=True)
    losses = [0.5, 0.4, 0.35, 0.36, 0.37, 0.38]
    print("\nEarlyStopping Simulation:")
    for ep, l in enumerate(losses, 1):
        should_stop = early_stopping(l, toy_model)
        if should_stop:
            print(f"✓ Early stopping successfully triggered at epoch {ep}.")
            break

    print("\n=== All utils.py Tests Successfully Completed ===")
