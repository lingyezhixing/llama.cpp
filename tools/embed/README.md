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
- log callback, model state callback (LOADING / READY / UNLOADING / UNLOADED / ERROR)
- aliases (request, info, `/props` lookup) and `default_sampling` values
- asynchronous load, async load cancellation, request pool queuing
- config validation (missing LoRA file, image token range, alias collision)
- HTTP frontend: health, API key check, CORS headers, preflight with Private Network Access, non-streaming and streaming chat, `/v1/models`, stop while streaming
- vision input through `mmproj` (when `--mmproj` is given)
- second model instance load / request / unload (when `--multi` is given)
- unknown model error, unload while a request is in flight, repeated unload

## Android library

`tools/embed/android` is a standalone Gradle library module:

- Kotlin API in package `com.ggml.llama.embed`:
  - `LlamaEngine`, `LlamaRequest`, `LlamaLoad`, `ProgressListener`, `RequestListener`
  - high-level chat: `ChatMessage`, `ChatRequest`, `ChatChunk`, `ChatResult`,
    `chatStream()` (Flow), `chat()` (suspend)
  - model state: `ModelState`, `ModelStateInfo`, `ModelStateListener`,
    `LlamaEngine.modelStates` (StateFlow)
- Backends for `arm64-v8a`: CPU + KleidiAI, Vulkan GPU (self-built), prebuilt Hexagon NPU
  (`libggml-hexagon.so` + HTP DSP skeletons from the pinned upstream Snapdragon release)
- Backends for `x86_64`: CPU + Vulkan (no NPU libraries)
- OpenCL is intentionally not included; `GGML_OPENCL=OFF`, `GGML_OPENMP=OFF`
- Shared ggml/llama libraries (`libggml-base.so`, `libggml-cpu.so`, `libggml-vulkan.so`,
  `libggml-hexagon.so`, `libggml.so`, `libllama.so`, `libllama-common.so`, `libmtmd.so`)
  plus `libllama_embed.so`; all with 16 KB page size alignment
- `minSdk = 28` (the Vulkan 1.1 symbols used by ggml-vulkan are available from API 28)
- Prebuilt Hexagon files are fetched at build time from the pinned upstream tag (`b13689`),
  SHA-256 verified, and extracted into `build/prebuilt`; no binary is committed to this repo
- Build requirements: NDK 29.0.13113456, CMake 3.31.6, Python 3 and a host C/C++ compiler
  (needed to build the Vulkan shader generator; on Windows run Gradle from a VS developer
  environment or have gcc/clang in PATH), and Vulkan headers including `vulkan/vulkan.hpp`
  (host Vulkan SDK or Vulkan-Headers). Requires network on first configure/build for
  KleidiAI, Shaderc sources and the Hexagon prebuilt package
- Depends on `kotlinx-coroutines-core` for `Flow` and suspending helpers

Build:

```sh
cd tools/embed/android
./gradlew assembleRelease
```

or open `tools/embed/android` as a library module in Android Studio. The AAR is written to
`tools/embed/android/build/outputs/aar/`.

Minimal Kotlin usage:

```kotlin
val engine = LlamaEngine.create(applicationContext, verbosity = 2, logToStderr = false, requestThreads = 4)
println(engine.listDevices()) // e.g. Vulkan0, HTP0, CPU

engine.addModelStateListener(ModelStateListener { info ->
    println("${info.id} -> ${info.state}")
})

// suspending / cancellable load
engine.loadModelAwait(
    """{"id":"test","model":"/path/to/model.gguf","mmproj":"/path/to/mmproj.gguf",
        "aliases":["my-model"],"n_ctx":2048,"n_threads":4,"n_gpu_layers":99,
        "devices":["Vulkan0"],"flash_attn":"off",
        "default_sampling":{"temperature":0.7,"top_k":40}}""",
    ProgressListener { stage, progress -> /* 0..1 */ }
)

// high-level streaming chat (Flow<ChatChunk>)
engine.chatStream(
    ChatRequest(
        model = "my-model",
        messages = listOf(ChatMessage("user", "Say hello")),
        maxTokens = 128,
    )
).collect { chunk -> print(chunk.content ?: "") }

// or collect the full answer
val result: ChatResult = engine.chat(ChatRequest(messages = listOf(ChatMessage("user", "Hi"))))

// low-level request uses the request worker pool and is auto-released after DONE
val req = engine.chat("test", rawRequestBodyJson, requestListener)
req.await()

engine.startHttp("""{"host":"127.0.0.1","port":0,"api_key":"secret"}""")
val info = engine.httpInfo()
engine.stopHttp()

engine.unloadModel("test")
engine.close()
```

Notes:

- Only one `LlamaEngine` may exist per process. Create it once and close it when done.
- `loadModel()` / `loadModelAsync().await()` / `request().await()` block the calling thread; call
  them off the main thread. `loadModelAwait()` and `chat()` are suspending; `Flow` callbacks are
  delivered on the collector context.
- Request execution uses a worker pool (`requestThreads`, default 4). A request owns no dedicated
  OS thread; its native handle is released automatically after DONE. `LlamaRequest.close()` only
  cancels/releases early and is safe after completion; from inside a listener callback it only
  cancels.
- Native logs on Android go to logcat with tag `llama-embed` (verbosity is the engine `verbosity`).
- The HTTP frontend binds a local socket; the app must hold `android.permission.INTERNET`.
  Keeping the HTTP frontend alive in background requires the app's own foreground service.
- Model config also supports `devices` (array of names from `listDevices()`, e.g. `"CPU"`,
  `"Vulkan0"`, `"HTP0"`), `flash_attn` (`"auto"`, `"on"`, `"off"`), `lora`,
  `mmproj_use_gpu`, `image_min_tokens`, `image_max_tokens`, `mtmd_batch_max_tokens`,
  `video_fps`; see `embed.h`.
- Hexagon NPU: pass a `Context` to `LlamaEngine.create(context, ...)`. The library copies the HTP
  skeletons from AAR assets to `filesDir/hexagon` and sets `GGML_HEXAGON_LIBHTP_DIR`, so it works
  even when the APK uses `extractNativeLibs=false`. The AAR manifest declares
  `<uses-native-library android:name="libcdsprpc.so" android:required="false"/>`; without it the
  Hexagon backend cannot open the vendor DSP RPC driver. Hexagon is only packaged for `arm64-v8a`.
- Vulkan notes from real Adreno 830 testing: `Ternary-Bonsai-2B` Q2_0 produced wrong output with
  Flash Attention `auto` and correct output with `flash_attn:"off"`; `Qwen3.5-2B` Q4_K_XL failed
  in the Adreno driver with `vk::Device::createComputePipeline: ErrorUnknown`. These look like
  Vulkan/Adreno driver or upstream model/shader issues; validate models per target device and
  consider defaulting `flash_attn` to `off` when Vulkan is selected for now.

## Updating the Hexagon prebuilt version

The Hexagon host library (`libggml-hexagon.so`) and HTP skeletons are not built locally: they
require the Qualcomm Hexagon SDK/Tools, so they are taken from the upstream Snapdragon release
package. `libggml-hexagon.so` dynamically links `libggml-base.so` and calls internal ggml symbols
that are not ABI-stable across commits. Mixing a prebuilt package from one upstream commit with
source from another is not supported.

Update flow, in this exact order:

1. Pick a pre-release tag `bNNNNN` and verify its commit (`gh release view bNNNNN ...` / upstream tag).
2. Fetch that tag and rebase the embed commits onto the exact commit (`git fetch upstream tag bNNNNN && git rebase bNNNNN`).
3. Update `hexagonPrebuiltTag` and recompute `hexagonPrebuiltSha256` in
   `tools/embed/android/build.gradle.kts` for `llama-bNNNNN-bin-android-arm64-snapdragon.tar.gz`.
4. Let Gradle download the pinned archive into `build/prebuilt` and extract only
   `libggml-hexagon.so` plus the `libggml-htp-v*.so` skeletons; CMake then builds our own
   `libggml-base.so`, `libggml-cpu.so`, `libggml-vulkan.so`, llama/common libraries from the
   same source tree and links the prebuilt Hexagon host library against our `libggml-base.so`.
5. Verify on an arm64 device: `listDevices()` contains `HTP0`, and a chat request with
   `"devices":["HTP0"]` succeeds.

Never update only the Gradle tag without rebasing the source, or rebase without updating the
prebuilt archive and its SHA-256; the prebuilt NPU library must be rebuilt/downloaded from the
same upstream commit as the rest of the engine.

## Current limitations / next steps

- Vulkan and Hexagon backends are new; only the Ternary-Bonsai-2B tests above were run on device.
  Hexagon host code and skeletons come from the pinned upstream pre-release and must stay matched
  to the source commit after rebases.
- The prebuilt Hexagon host library is compiled upstream with `-march=armv8.7a` flags; old arm64
  CPUs without those features may fault merely loading it. An optional lazy-load / device gate is
  still needed for heterogeneous device fleets.
- OpenCL is not included by design.
- A queued request canceled before a worker picks it up is only released once a worker is free.
- Canceling an active model load does not interrupt `llama_model_load`; it unloads after unpacking.
- No model download / SAF `content://` / fd paths; app passes real local file paths.
- No memory budget/auto-eviction, no idle sleep / context checkpoint controls exposed yet.
- `server-context` is an internal llama.cpp layer; keep the glue code thin and expect adaptation work when syncing upstream.
