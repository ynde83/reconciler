import asyncio
import os

import nats
from nats.js.api import StreamConfig

MAX_AGE_SEC = 24 * 60 * 60


# create the MLOPS stream if it does not exist
async def main():
    nc = await nats.connect(os.environ.get("NATS_URL", "nats://localhost:4222"))
    js = nc.jetstream()

    try:
        info = await js.stream_info("MLOPS")
        print("stream exists:", info.config.subjects)
    except nats.js.errors.NotFoundError:
        config = StreamConfig(
            name="MLOPS",
            subjects=["mlops.>"],
            max_age=MAX_AGE_SEC,
            duplicate_window=120,
        )
        await js.add_stream(config)
        print("stream created: MLOPS")
    await nc.close()


asyncio.run(main())
