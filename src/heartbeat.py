import time

from transformers import TrainerCallback


def format_heartbeat(step: int, logs: dict, elapsed_s: float) -> str:
    loss = logs.get("loss")
    lr = logs.get("learning_rate")
    loss_s = f"{loss:.3f}" if isinstance(loss, (int, float)) else "n/a"
    lr_s = f"{lr:.2e}" if isinstance(lr, (int, float)) else "n/a"
    return f"HEARTBEAT step={step} loss={loss_s} lr={lr_s} elapsed={elapsed_s:.1f}s"


class HeartbeatCallback(TrainerCallback):
    """Prints a timestamped heartbeat every `every` logged steps so a Colab
    session is visibly alive and progress is trackable."""

    def __init__(self, every: int = 50):
        self.every = every
        self._start = None

    def on_train_begin(self, args, state, control, **kwargs):
        self._start = time.time()

    def on_log(self, args, state, control, logs=None, **kwargs):
        if not logs or self._start is None:
            return
        step = state.global_step
        if step % self.every == 0 or step == state.max_steps:
            print(format_heartbeat(step, logs, time.time() - self._start), flush=True)
