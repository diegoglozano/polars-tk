import polars as pl
import tiktoken

from polars_tk import tokenize
from polars.testing import assert_frame_equal

from time import perf_counter

from pathlib import Path

DATA_PATH = Path("data")

df = (
    pl
    .scan_parquet(
        DATA_PATH / "*.parquet",
    )
    .head(10_000)
    .select("text")
    .collect(engine="streaming")
)

start_plugin = perf_counter()
out_plugin = (
    df
    .with_columns(
        tokens=tokenize("text"),
    )
)
end_plugin = perf_counter()
print(f"plugin time: {end_plugin - start_plugin}")

start_tiktoken = perf_counter()
encoder = tiktoken.get_encoding("o200k_base")
out_tiktoken = (
    df
    .with_columns(
        pl
        .col("text")
        .map_elements(
            lambda x: encoder.encode(x),
            return_dtype=pl.List(pl.UInt32),
        )
        .alias("tokens"),
    )
)
end_tiktoken = perf_counter()
print(f"tiktoken time: {end_tiktoken - start_tiktoken}")

(
    assert_frame_equal(
        out_tiktoken,
        out_plugin,
    )
)
