# forwards /predict inputs to drift-evaluator in the background
import time

from app.logging_json import log

ERROR_LOG_INTERVAL = 60.0
# -inf so the first error is always logged
_last_error_log = float("-inf")


# True if at least interval seconds passed since the last log
def should_log(now: float, last: float, interval: float) -> bool:
    return now - last >= interval


# posts features to the evaluator, never raises, logs errors at most once per interval
async def forward_to_evaluator(client, url: str, features: list[float]):
    global _last_error_log
    if not url:
        return

    try:
        r = await client.post(url, json={"features": features})
        if r.status_code != 202:
            raise RuntimeError(f"unexpected status: {r.status_code}")

    except Exception as e:  # noqa: BLE001
        now = time.monotonic()
        if should_log(now, _last_error_log, ERROR_LOG_INTERVAL):
            log("WARNING", "evaluator_forward_failed", url=url, error=repr(e))
            _last_error_log = now
