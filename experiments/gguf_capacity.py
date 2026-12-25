"""Plan shared KV reservations for homogeneous SLIE requests without allocating KV."""
import argparse
import subprocess

if __package__:
    from .capacity import estimate
else:
    from capacity import estimate


def plan(layout, backend, kv_format, pool_slots, active, tokens, shared_prefix):
    lines = layout.splitlines()
    if not lines or lines[0] != "Valid dense Qwen2 layout":
        raise ValueError("Expected validated dense Qwen2 layout")
    fields = dict(line.split(": ", 1) for line in lines[1:] if ": " in line)
    context = int(fields["Context"])
    if tokens > context:
        raise ValueError(f"Request including output exceeds {context} positions")
    if not 0 <= shared_prefix <= tokens - 2:
        raise ValueError("Leave room for a private prompt token and a generated token")
    page = {"cpu": 16, "metal": 64}[backend]
    capacity = pool_slots // page * page
    if capacity < page:
        raise ValueError("Pool must hold at least one page")
    # The final sampled token is returned without another forward pass.
    result = estimate(layers=int(fields["Layers"]), kv_heads=int(fields["KV heads"]),
                      head_dim=int(fields["Head width"]), kv_format=kv_format,
                      page_tokens=page, tokens=tokens-1, active=active,
                      shared_prefix=shared_prefix)
    shared = result["shared KV slots"]
    required = result["physical KV slots"]
    private = (required - shared) // active
    cost = result["KV bytes/token"]
    return {
        "model positions per request": context,
        "pool slots after page rounding": capacity,
        "full pool KV bytes": capacity * cost,
        "public slots": shared,
        "private slots per request": private,
        "slots for requested batch": required,
        "KV bytes for requested batch": required * cost,
        "slots saved by sharing": shared * (active - 1),
        "KV-limited request count": max(0, (capacity - shared) // private),
        "batch fits slot budget": required <= capacity,
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("model")
    parser.add_argument("--cli", default="build/slie")
    parser.add_argument("--backend", choices=("cpu", "metal"), default="cpu")
    parser.add_argument("--kv-format", choices=("fp32", "bf16", "int8", "int4", "fp8_e4m3fn"), default="fp32")
    parser.add_argument("--pool-slots", required=True, type=int)
    parser.add_argument("--active", required=True, type=int)
    parser.add_argument("--tokens", required=True, type=int, help="prompt plus requested output per user")
    parser.add_argument("--shared-prefix", type=int, default=0)
    args = vars(parser.parse_args())
    try:
        layout = subprocess.check_output([args.pop("cli"), "validate", args.pop("model")], text=True)
        for label, value in plan(layout, **args).items():
            print(f"{label}: {value}")
    except (ValueError, KeyError, OSError, subprocess.CalledProcessError) as error:
        parser.error(str(error))
