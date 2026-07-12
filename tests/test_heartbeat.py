from src.heartbeat import format_heartbeat, HeartbeatCallback


def test_format_heartbeat_has_fields():
    line = format_heartbeat(100, {"loss": 1.234, "learning_rate": 2e-4}, 42.0)
    assert "HEARTBEAT" in line
    assert "step=100" in line
    assert "loss=1.234" in line
    assert "42.0s" in line


def test_callback_is_trainer_callback():
    from transformers import TrainerCallback

    assert isinstance(HeartbeatCallback(every=10), TrainerCallback)
