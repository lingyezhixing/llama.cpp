// Process-internal inference engine for embedding llama.cpp in apps.
// C ABI only: safe to expose from a shared library / JNI wrapper.

#pragma once

#include <stddef.h>

#ifdef __cplusplus
extern "C" {
#endif

#if defined(_WIN32)
#  if defined(LE_BUILD_SHARED)
#    define LE_API __declspec(dllexport)
#  elif defined(LE_USE_SHARED)
#    define LE_API __declspec(dllimport)
#  else
#    define LE_API
#  endif
#elif defined(__GNUC__) || defined(__clang__)
#  define LE_API __attribute__((visibility("default")))
#else
#  define LE_API
#endif

typedef struct le_engine  le_engine;
typedef struct le_request le_request;

typedef enum le_status {
    LE_OK = 0,
    LE_ERROR_INVALID_ARGUMENT = 1,
    LE_ERROR_NOT_FOUND = 2,
    LE_ERROR_NOT_READY = 3,
    LE_ERROR_BUSY = 4,
    LE_ERROR_CANCELLED = 5,
    LE_ERROR_OUT_OF_MEMORY = 6,
    LE_ERROR_LOAD_FAILED = 7,
    LE_ERROR_UNSUPPORTED = 8,
    LE_ERROR_INTERNAL = 9,
    LE_ERROR_TIMEOUT = 10,
    LE_ERROR_BUFFER_TOO_SMALL = 11,
} le_status;

typedef enum le_event_type {
    LE_EVENT_HEADERS = 0, // HTTP-like status and content type, before any data
    LE_EVENT_DATA = 1,    // one body chunk (raw bytes, valid only during the callback)
    LE_EVENT_DONE = 2,    // terminal event, always emitted last
    LE_EVENT_ERROR = 3,   // native error before an HTTP-like response could be produced
} le_event_type;

typedef struct le_event {
    int         type;
    int         status;        // HTTP-like status for HEADERS / DONE, native status for ERROR
    int         canceled;      // 1 if the request was canceled, valid for DONE
    const char * content_type; // valid for HEADERS
    const char * data;         // chunk bytes for DATA, utf-8 message for ERROR
    size_t      data_len;
} le_event;

typedef void (*le_event_cb)(const le_event * event, void * user_data);

// stage is a short utf-8 name ("text_model", "mmproj_model", "ready", ...), progress is 0..1
typedef void (*le_progress_cb)(const char * stage, float progress, void * user_data);

typedef struct le_engine_config {
    unsigned int struct_size; // sizeof(le_engine_config), 0 also accepted
    int          verbosity;   // 0..5, default 3 (info)
    int          log_to_stderr; // default 1, set to 0 to silence logs
} le_engine_config;

// Create the process-wide engine. Only one engine may exist at a time; returns NULL if one exists
// or initialisation fails. All model/request handles belong to the engine and must be released
// before le_engine_destroy().
LE_API le_engine * le_engine_create(const le_engine_config * config);

// Unloads all remaining models (canceling in-flight requests) and frees the global backend state.
LE_API void le_engine_destroy(le_engine * engine);

// Load a model from a JSON config. Blocks the calling thread until loading finishes or fails.
//
// Config fields (all optional unless noted):
//   "id"             string, required, unique model id
//   "model"          string, required, local GGUF path
//   "mmproj"         string, multimodal projector GGUF path
//   "n_ctx"          int, 0 = model default
//   "n_batch"        int, default 2048
//   "n_ubatch"       int, default 512
//   "n_threads"      int, default number of math cores
//   "n_threads_batch" int, default same as n_threads
//   "n_gpu_layers"   int, default 0 (CPU only)
//   "n_parallel"     int, default 1
//   "kv_unified"     bool, default false
//   "embedding"      bool, default false
//   "flash_attn"     "auto" | "on" | "off"
//   "cache_type_k"   "f16" | "q8_0" | ... (GGML type names)
//   "cache_type_v"   "f16" | "q8_0" | ...
//   "chat_template"  string, override chat template
//   "use_jinja"      bool, default true
//   "fit"            bool, default false
//   "warmup"         bool, default true
//
// Returns a le_status. On failure, error_buf (if non-null) receives a null-terminated message.
LE_API int le_engine_load_model(
        le_engine * engine,
        const char * config_json,
        le_progress_cb progress_cb,
        void * progress_user_data,
        char * error_buf,
        size_t error_buf_size);

// Unload a model synchronously: rejects new requests, cancels in-flight requests and waits until
// they finish, then frees the model and its context. Returns LE_ERROR_NOT_FOUND for an unknown id.
LE_API int le_engine_unload_model(le_engine * engine, const char * model_id);

// Write model info JSON into buf. *buf_size is in/out: capacity in, required size (including NUL)
// out. Returns LE_OK, or LE_ERROR_BUFFER_TOO_SMALL when the buffer is too small.
LE_API int le_engine_get_model_info(le_engine * engine, const char * model_id, char * buf, size_t * buf_size);

// Write a JSON array of loaded models (id, state) into buf, same buffer convention as above.
LE_API int le_engine_list_models(le_engine * engine, char * buf, size_t * buf_size);

// Start an optional HTTP frontend exposing the OpenAI-compatible routes to other apps on this
// device (for example a browser extension). Requests are dispatched in-process to the matching
// model instance; there is no subprocess. The "model" field of each request selects the instance
// (optional when exactly one model is loaded).
//
// Config JSON (all fields optional):
//   "host"         string, default "127.0.0.1"; use a loopback address unless the app has its own
//                  firewall/security story
//   "port"         int, default 0 (ephemeral; read the bound port with le_engine_http_get_info)
//   "api_key"      string, default empty; when set, require "Authorization: Bearer <key>" or
//                  "X-Api-Key: <key>" on all routes except /health and /v1/health
//   "cors_origins" string, default "*"; "*", "localhost", or comma-separated origins
//
// Returns LE_OK, LE_ERROR_BUSY if already running, or another status on error.
LE_API int le_engine_http_start(le_engine * engine, const char * config_json, char * error_buf, size_t error_buf_size);

// Stop the HTTP frontend: cancels in-flight HTTP requests and waits for their handlers to finish.
LE_API void le_engine_http_stop(le_engine * engine);

// Write HTTP status JSON ({"running":bool,"host":...,"port":...,"url":...}) into buf, same buffer
// convention as above.
LE_API int le_engine_http_get_info(le_engine * engine, char * buf, size_t * buf_size);

// Submit an in-process request using the same path and JSON body as the llama-server routes
// (for example "/v1/chat/completions"). The request runs on a background thread; events are
// delivered to cb on that thread in order: HEADERS, DATA..., DONE.
//
// model_id selects the model instance. NULL or "" selects the only loaded model.
// The returned handle must be released with le_request_destroy(). On invalid arguments NULL is
// returned.
LE_API le_request * le_engine_request(
        le_engine * engine,
        const char * model_id,
        const char * path,
        const char * body,
        le_event_cb cb,
        void * user_data);

// Thread-safe: ask the request to stop. It stops at the next polling point (up to ~1 s) and emits
// DONE with canceled = 1.
LE_API void le_request_cancel(le_request * request);

// Wait until the request emits DONE and its background thread has finished.
// timeout_ms < 0 blocks indefinitely. Returns LE_OK or LE_ERROR_TIMEOUT.
LE_API int le_request_wait(le_request * request, int timeout_ms);

// Cancel (if still running), join the worker thread and free the handle.
// Must not be called from inside the request callback.
LE_API void le_request_destroy(le_request * request);

#ifdef __cplusplus
}
#endif
