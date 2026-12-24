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
- `jni/embed_jni.cpp`: JNI bridge (Registers natives on `com.ggml.llama.embed.NativeBridge`)
- `android/`: Android library Gradle project with the Kotlin API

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

## Android library

`tools/embed/android` is a standalone Gradle library module:

- Kotlin API in package `com.ggml.llama.embed`: `LlamaEngine`, `LlamaRequest`,
  `ProgressListener`, `RequestListener`
- Native code builds one `libllama_embed.so` per ABI (all llama.cpp dependencies are static),
  for `arm64-v8a` and `x86_64`, with 16 KB page size alignment
- Uses NDK 29.0.13113456 and CMake 3.31.6; CPU backend, OpenMP and KleidiAI are off for now

Build:

```sh
cd tools/embed/android
./gradlew assembleRelease
```

or open `tools/embed/android` as a library module in Android Studio. The AAR is written to
`tools/embed/android/build/outputs/aar/`.

Minimal Kotlin usage:

```kotlin
val engine = LlamaEngine.create(verbosity = 2, logToStderr = false)
engine.loadModel("""{"id":"test","model":"/path/to/model.gguf","mmproj":"/path/to/mmproj.gguf","n_ctx":2048,"n_threads":4}""")

val req = engine.chat("test", chatRequestBodyJson, object : RequestListener {
    override fun onHeaders(status: Int, contentType: String?) {}
    override fun onData(data: ByteArray) { /* SSE chunk bytes */ }
    override fun onDone(status: Int, canceled: Boolean) {}
    override fun onError(status: Int, message: String) {}
})
req.await()
req.close()

engine.startHttp("""{"host":"127.0.0.1","port":0,"api_key":"secret"}""")
val info = engine.httpInfo()
engine.stopHttp()
engine.unloadModel("test")
engine.close()
```

Notes:

- Only one `LlamaEngine` may exist per process. Create it once and close it when done.
- All calls block the calling thread except the listener callbacks; call them off the main thread.
- Listener callbacks run on the native request thread. Do not call `LlamaRequest.close()` from
  inside a listener callback.
- The HTTP frontend binds a local socket; the app must hold `android.permission.INTERNET`.
  Keeping the HTTP frontend alive in background requires the app's own foreground service.
- Native log output currently goes to stderr/stdout, not logcat.

## Current limitations / next steps

- One OS thread per in-process request; replace with a pool if request concurrency grows.
- Android build is CPU-only so far (no KleidiAI/OpenMP/Vulkan tuning yet).
- No model aliases beyond the model id yet, no LoRA hot swap, no idle sleep / context checkpoint controls exposed.
- `server-context` is an internal llama.cpp layer; keep the glue code thin and expect adaptation work when syncing upstream.
