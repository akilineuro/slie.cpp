"""Estimate a dense decoder's KV cache on one device or across a pooled budget."""
import argparse
import math


def estimate(total=70, weights=50, learning=10, runtime=4, layers=32,
             kv_heads=8, head_dim=128, element_bytes=2, tokens=8192, active=32,
             shared_prefix=0, page_tokens=16, kv_format="custom"):
    sizes = (layers, kv_heads, head_dim, element_bytes, tokens, active, page_tokens)
    budgets = (total, weights, learning, runtime)
    if any(n <= 0 for n in sizes) or any(not math.isfinite(x) or x < 0 for x in budgets):
        raise ValueError("Use positive dimensions and finite nonnegative GB budgets")
    if not 0 <= shared_prefix <= tokens:
        raise ValueError("Shared prefix must be within the request length")
    width = kv_heads * head_dim
    row_bytes = {"fp32": width * 4, "bf16": width * 2, "fp8_e4m3fn": width,
                 "int4": (width + 1) // 2 + 4 * ((width + 15) // 16),
                 "int8": width + 4 * ((width + 31) // 32), "custom": width * element_bytes}
    if kv_format not in row_bytes:
        raise ValueError("Unknown KV format")
    per_token = 2 * layers * row_bytes[kv_format]
    rounded = ((tokens + page_tokens - 1) // page_tokens) * page_tokens
    shared = shared_prefix // page_tokens * page_tokens
    slots = shared + active * (rounded - shared)
    per_request = per_token * rounded
    available = round(total * 1e9) - sum(round(x * 1e9) for x in budgets[1:])
    private = per_token * (rounded - shared)
    remaining = available - per_token * shared
    maximum = max(0, remaining // private) if private else (math.inf if remaining >= 0 else 0)
    return {
        "KV slots within available budget": max(0, available // (per_token * page_tokens)) * page_tokens,
        "physical KV slots": slots,
        "shared KV slots": shared,
        "KV bytes/token": per_token,
        "KV GB/request": per_request / 1e9,
        "KV GB for active requests": slots * per_token / 1e9,
        "remaining GB (negative means deficit)": (available - slots * per_token) / 1e9,
        "ideal maximum active requests": maximum,
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__ + " Budgets use decimal GB.",
                                     formatter_class=argparse.ArgumentDefaultsHelpFormatter)
    import inspect
    for key, param in inspect.signature(estimate).parameters.items():
        if key == "kv_format":
            parser.add_argument("--kv-format", choices=("custom", "fp32", "bf16", "int8", "int4", "fp8_e4m3fn"),
                                default=param.default, help="custom uses --element-bytes")
            continue
        parser.add_argument("--" + key.replace("_", "-"), default=param.default,
                            type=float if key in ("total", "weights", "learning", "runtime") else int,
                            help="GB" if key in ("total", "weights", "learning", "runtime") else "count")
    try:
        for label, value in estimate(**vars(parser.parse_args())).items():
            print(f"{label}: {value}")
    except ValueError as error:
        parser.error(str(error))
