# json logging: one json object per line, uvicorn logs included
import json
import logging
import sys
from datetime import UTC, datetime

SERVICE = "drift-evaluator"


# format log records as single json lines
class JsonFormatter(logging.Formatter):
    # render one record as a json string
    def format(self, record: logging.LogRecord) -> str:
        data = {
            "time": datetime.fromtimestamp(record.created, UTC)
            .isoformat(timespec="milliseconds")
            .replace("+00:00", "Z"),
            "level": record.levelname,
            "service": SERVICE,
        }

        # uvicorn access line -> separate fields
        if (
            record.name == "uvicorn.access"
            and isinstance(record.args, tuple)
            and len(record.args) == 5
        ):
            client, method, path, _, status = record.args
            data.update(
                msg="http_request",
                method=method,
                path=path,
                status=status,
                client=client,
            )
        else:
            data["msg"] = record.getMessage()

        data.update(getattr(record, "fields", {}))

        if record.exc_info:
            data["exc_info"] = self.formatException(record.exc_info)
        return json.dumps(data, default=str)


# send all logs, uvicorn included, to stdout as json
def setup_logging():
    handler = logging.StreamHandler(sys.stdout)
    handler.setFormatter(JsonFormatter())

    root = logging.getLogger()
    root.handlers = [handler]
    root.setLevel(logging.INFO)

    for name in ("uvicorn", "uvicorn.error", "uvicorn.access"):
        lg = logging.getLogger(name)
        lg.handlers = []
        lg.propagate = True


logger = logging.getLogger(SERVICE)


# log a message with extra json fields
def log(level: str, msg: str, **fields):
    logger.log(getattr(logging, level), msg, extra={"fields": fields})
