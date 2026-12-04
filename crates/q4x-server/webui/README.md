# webui

The chat UI served at `/` by `q4x serve` is [llama.cpp](https://github.com/ggml-org/llama.cpp)'s chat app
(`ui/apps/chat`, Llama Chat), by Georgi Gerganov and the ggml authors, MIT licensed: see
[LICENSE-llama.cpp](LICENSE-llama.cpp). `dist/` is its static build output, embedded directly into
the `q4x` server binary at compile time via `rust-embed` so `q4x serve` works standalone with zero
external asset paths required (an optional `--webui-dir <DIR>` flag overrides the embedded bundle).

```bash
./build.sh            # rebuild dist/ from the pinned llama.cpp commit (needs git, node 20+, npm, python3)
./build.sh <commit>   # or from another commit
```
