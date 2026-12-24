# llama-embed: process-internal embedding engine

`llama-embed` reuses the `server-context` inference core (`server_context`, `server_routes`, `server_queue`) without `llama-server`'s process management, CLI argument parsing, UI or subprocess router.

Design:

- One process-wide engine (`le_engine_create`), backed by a single `llama_backend_init` / `llama_backend_free` lifetime.
- Each loaded model is a `ModelInstance`: its own `common_params`, `server_context`, `server_routes`, inference thread and request tracking.
- In-process requests call `server_routes` handlers directly through a synthetic `server_http_req` and consume `server_http_res::next()` / `data`. No HTTP round trip, no socket.
- An optional single-port HTTP frontend (`le_engine_http_start`) exposes the same handlers to other apps on the device (OpenAI-compatible chat/completions/models, tokenize, embeddings, etc.). Requests are dispatched in-process to the selected model instance by the JSON `model` field.
- Model load/unload is explicit. Loading and unloading are serialized; unloading cancels in-flight requests (in-process and HTTP), waits for them, stops the inference thread and frees the model.
- All exported entry points use the C ABI in `embed.h`; callbacks run on worker threads.

Layout:

- `embed.h`: public C ABI and config documentation
- `embed-internal.h`: shared internal types and helper declarations
- `embed-config.cpp`: model config JSON -> `common_params`
- `embed-engine.cpp`: engine lifetime, model instances, in-process requests, C ABI
- `embed-http.cpp`: optional HTTP frontend and its C ABI
- `embed-test.cpp`: desktop test harness (`llama-embed-test`)

## Build on Windows (MSVC)

Run from a Visual Studio x64 developer environment:

```bat
cmake -S . -B build-embed -G Ninja -DCMAKE_BUILD_TYPE=Release ^
  -DGGML_CUDA=OFF -DLLAMA_BUILD_EMBED=ON -DLLAMA_BUILD_SERVER=ON ^
  -DLLAMA_BUILD_TESTS=OFF -DLLAMA_BUILD_EXAMPLES=OFF -DLLAMA_BUILD_APP=OFF
cmake --build build-embed --target llama-embed-test
```

`LLAMA_BUILD_SERVER=ON` is currently required because `server-context` lives under `tools/server`.
`embed` itself does not link `llama-server-impl`, the router, the service socket, `llama-ui` or `llama-cli`.

## Run the test harness

```bat
build-embed\bin\llama-embed-test.exe ^
  --model E:\models\LLM\GGUF\Ternary-Bonsai-2-2B\Ternary-Bonsai-2-2B-Q2_0.gguf ^
  --mmproj E:\models\LLM\GGUF\Ternary-Bonsai-2-2B\Ternary-Bonsai-2-2B-mmproj-Q8_0.gguf ^
  --n-ctx 2048 --threads 4 --multi
```

The harness checks:

- load / list / info, non-streaming and streaming chat
- cancellation of an in-process stream
- HTTP frontend: health, API key check, CORS headers, preflight with Private Network Access, non-streaming and streaming chat, `/v1/models`, stop while streaming
- vision input through `mmproj` (when `--mmproj` is given)
- second model instance load / request / unload (when `--multi` is given)
- unknown model error, unload while a request is in flight, repeated unload

## Current limitations / next steps

- No JNI / Android build target yet; the C ABI is ready for a thin JNI wrapper.
- One OS thread per in-process request; replace with a pool if request concurrency grows.
- HTTP frontend is Windows-desktop tested; Android will need the app's foreground service for background serving.
- No model aliases beyond the model id yet, no LoRA hot swap, no idle sleep / context checkpoint controls exposed.
- `server-context` is an internal llama.cpp layer; keep the glue code thin and expect adaptation work when syncing upstream.
