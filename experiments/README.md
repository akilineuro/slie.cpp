# Research modules

These modules support the regression suite, diagnostic tools and selected research reproductions. The live inference implementation lives in [native engine](../src/engine.cpp) and the controller in [deployment module](../python/slie_cpp/deployment.py).

- [Gemma transfer](dense_transfer.py) and [restart](dense_restart.py) are the paired CUDA demonstration. See [the setup and checkpoint requirements](../docs/GEMMA3.md#reproduce).
- [Phase B](phase_b_probe.py) and [the comparison driver](phase_b_compare.py) analyze historical Qwen weight updates. Replaying them requires archived deltas and test panels.
- [Coding sessions](transfer_session.py) use local, approved synthetic tasks. Historical drivers may require specific earlier model artifacts.

Run the [test suite](../CONTRIBUTING.md) from the repository root. Avoid running the experiment directory as a batch. Individual drivers can train candidates, allocate GPU memory and write local artifacts.
