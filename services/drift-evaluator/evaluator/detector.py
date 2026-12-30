# confirm drift after two checks in a row, stay silent during cooldown
class DriftDetector:
    def __init__(self, cooldown_sec: float):
        self.cooldown_sec = cooldown_sec
        self.state = "WARMUP"
        self.cooldown_until = 0.0

    # apply one check result, return true when drift is confirmed
    def update(self, is_drift: bool, now: float) -> bool:
        # stay silent during cooldown
        if now < self.cooldown_until:
            self.state = "COOLDOWN"
            return False

        if is_drift:
            if self.state == "SUSPECTED":
                self.state = "CONFIRMED"
                return True
            self.state = "SUSPECTED"
            return False

        self.state = "OK"
        return False

    # start the silence after the event is published
    def start_cooldown(self, now: float) -> None:
        self.state = "COOLDOWN"
        self.cooldown_until = now + self.cooldown_sec

    # return seconds left in cooldown
    def cooldown_remaining(self, now: float) -> float:
        return max(0.0, self.cooldown_until - now)
