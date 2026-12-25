"""Estimate steady-state token demand. No network or model access."""
import argparse
from fractions import Fraction


def demand(users, active_fraction, decode_rate, prompt_tokens, output_tokens, reused_tokens):
    """Each active user continuously decodes, with one stream per user."""
    counts = users, decode_rate, prompt_tokens, output_tokens, reused_tokens
    if any(type(n) is not int for n in counts) or min(users, decode_rate, output_tokens) <= 0:
        raise ValueError("users, decode rate and output length must be positive integers")
    if not 0 < active_fraction <= 1 or not 0 <= reused_tokens <= prompt_tokens:
        raise ValueError("invalid active fraction or prefix reuse")
    streams = users * Fraction(active_fraction)
    decode = streams * decode_rate
    requests = decode / output_tokens
    return streams, requests, requests * (prompt_tokens - reused_tokens), decode


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--users", type=int, nargs="+", required=True)
    parser.add_argument("--active-fraction", type=Fraction, default=Fraction(1, 100))
    parser.add_argument("--decode-rate", type=int, default=20)
    parser.add_argument("--prompt-tokens", type=int, default=1024)
    parser.add_argument("--output-tokens", type=int, default=200)
    parser.add_argument("--reused-tokens", type=int, default=0)
    args = parser.parse_args()
    print("users,mean_decoding_streams,requests_per_s,uncached_prompt_tokens_per_s,output_tokens_per_s")
    try:
        for users in args.users:
            row = demand(users, args.active_fraction, args.decode_rate,
                         args.prompt_tokens, args.output_tokens, args.reused_tokens)
            print(users, *(f"{float(n):.4f}" for n in row), sep=",")
    except ValueError as error:
        parser.error(str(error))
