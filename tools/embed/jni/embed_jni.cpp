// JNI bridge between the Android/Kotlin API and the embed C ABI.

#include "embed.h"

#include <jni.h>

#include <atomic>
#include <condition_variable>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <deque>
#include <functional>
#include <memory>
#include <mutex>
#include <string>
#include <thread>
#include <unordered_map>
#include <vector>

#ifdef __ANDROID__
#include <android/log.h>
#define JNI_LOGE(...) __android_log_print(ANDROID_LOG_ERROR, "llama-embed", __VA_ARGS__)
#else
#define JNI_LOGE(...) std::fprintf(stderr, __VA_ARGS__)
#endif

namespace {

static JavaVM * g_vm = nullptr;

// global maps of live native request/load handles, keyed by Kotlin-side handle ids
struct JniRequest;
struct JniLoadOp;

static std::atomic<jlong> g_next_id{1};
static std::mutex g_maps_mu;
static std::unordered_map<jlong, std::shared_ptr<JniRequest>> g_requests;
static std::unordered_map<jlong, std::shared_ptr<JniLoadOp>> g_loads;

// single cleanup thread for requests and loads whose callback completed
static std::mutex g_cleanup_mu;
static std::condition_variable g_cleanup_cv;
static std::deque<std::function<void()>> g_cleanup_jobs;
static std::thread g_cleanup_thread;

static void cleanup_loop() {
    for (;;) {
        std::function<void()> job;
        {
            std::unique_lock<std::mutex> lock(g_cleanup_mu);
            g_cleanup_cv.wait(lock, []() { return !g_cleanup_jobs.empty(); });
            job = std::move(g_cleanup_jobs.front());
            g_cleanup_jobs.pop_front();
        }
        job();
    }
}

static void cleanup_push(std::function<void()> job) {
    {
        std::lock_guard<std::mutex> lock(g_cleanup_mu);
        g_cleanup_jobs.push_back(std::move(job));
    }
    g_cleanup_cv.notify_one();
}

// UTF-8 <-> UTF-16 conversion (JNI modified UTF-8 is not standard UTF-8)

static std::string jstring_to_utf8(JNIEnv * env, jstring s) {
    if (s == nullptr) {
        return {};
    }
    const jsize len = env->GetStringLength(s);
    const jchar * chars = env->GetStringChars(s, nullptr);
    if (chars == nullptr) {
        return {};
    }

    std::string out;
    out.reserve((size_t) len * 3);
    for (jsize i = 0; i < len; i++) {
        uint32_t cp = chars[i];
        if (cp >= 0xD800 && cp <= 0xDBFF && i + 1 < len) {
            const uint32_t lo = chars[i + 1];
            if (lo >= 0xDC00 && lo <= 0xDFFF) {
                cp = 0x10000 + ((cp - 0xD800) << 10) + (lo - 0xDC00);
                i++;
            }
        }
        if (cp < 0x80) {
            out.push_back((char) cp);
        } else if (cp < 0x800) {
            out.push_back((char) (0xC0 | (cp >> 6)));
            out.push_back((char) (0x80 | (cp & 0x3F)));
        } else if (cp < 0x10000) {
            out.push_back((char) (0xE0 | (cp >> 12)));
            out.push_back((char) (0x80 | ((cp >> 6) & 0x3F)));
            out.push_back((char) (0x80 | (cp & 0x3F)));
        } else {
            out.push_back((char) (0xF0 | (cp >> 18)));
            out.push_back((char) (0x80 | ((cp >> 12) & 0x3F)));
            out.push_back((char) (0x80 | ((cp >> 6) & 0x3F)));
            out.push_back((char) (0x80 | (cp & 0x3F)));
        }
    }
    env->ReleaseStringChars(s, chars);
    return out;
}

static jstring utf8_to_jstring(JNIEnv * env, const std::string & s) {
    const size_t n = s.size();
    std::u16string out;
    out.reserve(n);
    size_t i = 0;
    while (i < n) {
        uint32_t cp = (unsigned char) s[i];
        if (cp < 0x80) {
            i += 1;
        } else if ((cp & 0xE0) == 0xC0 && i + 1 < n) {
            cp = ((cp & 0x1F) << 6) | ((unsigned char) s[i + 1] & 0x3F);
            i += 2;
        } else if ((cp & 0xF0) == 0xE0 && i + 2 < n) {
            cp = ((cp & 0x0F) << 12) | (((unsigned char) s[i + 1] & 0x3F) << 6) | ((unsigned char) s[i + 2] & 0x3F);
            i += 3;
        } else if ((cp & 0xF8) == 0xF0 && i + 3 < n) {
            cp = ((cp & 0x07) << 18) | (((unsigned char) s[i + 1] & 0x3F) << 12) | (((unsigned char) s[i + 2] & 0x3F) << 6) | ((unsigned char) s[i + 3] & 0x3F);
            i += 4;
        } else {
            cp = 0xFFFD;
            i += 1;
        }
        if (cp <= 0xFFFF) {
            out.push_back((char16_t) cp);
        } else {
            cp -= 0x10000;
            out.push_back((char16_t) (0xD800 + (cp >> 10)));
            out.push_back((char16_t) (0xDC00 + (cp & 0x3FF)));
        }
    }
    return env->NewString(reinterpret_cast<const jchar *>(out.data()), (jsize) out.size());
}

static JNIEnv * current_env(bool & attached) {
    attached = false;
    JNIEnv * env = nullptr;
    if (g_vm == nullptr) {
        return nullptr;
    }
    const jint rc = g_vm->GetEnv((void **) &env, JNI_VERSION_1_6);
    if (rc == JNI_OK) {
        return env;
    }
    if (rc == JNI_EDETACHED) {
        if (g_vm->AttachCurrentThread(&env, nullptr) == JNI_OK) {
            attached = true;
            return env;
        }
    }
    return nullptr;
}

static le_engine * engine_from_handle(jlong handle) {
    return reinterpret_cast<le_engine *>((intptr_t) handle);
}

// Android logcat sink for native engine logs

static void jni_log_cb(int level, const char * message, void * user_data) {
    (void) user_data;
#ifdef __ANDROID__
    int prio = ANDROID_LOG_INFO;
    switch (level) {
        case LE_LOG_LEVEL_DEBUG: prio = ANDROID_LOG_DEBUG; break;
        case LE_LOG_LEVEL_INFO:  prio = ANDROID_LOG_INFO;  break;
        case LE_LOG_LEVEL_WARN:  prio = ANDROID_LOG_WARN;  break;
        case LE_LOG_LEVEL_ERROR: prio = ANDROID_LOG_ERROR; break;
        default:                 prio = ANDROID_LOG_INFO;  break;
    }
    __android_log_print(prio, "llama-embed", "%s", message != nullptr ? message : "");
#else
    std::fprintf(stderr, "%s", message != nullptr ? message : "");
#endif
}

// model state listener

static std::recursive_mutex g_state_mu;
static jobject g_state_listener = nullptr;
static jmethodID g_state_mid = nullptr;

static void jni_model_state_cb(const char * model_id, int state, int status, const char * error, void * user_data) {
    (void) user_data;
    std::lock_guard<std::recursive_mutex> lock(g_state_mu);
    if (g_state_listener == nullptr) {
        return;
    }
    bool attached = false;
    JNIEnv * env = current_env(attached);
    if (env == nullptr) {
        return;
    }
    const jstring js_id  = utf8_to_jstring(env, model_id != nullptr ? model_id : "");
    const jstring js_err = error != nullptr ? utf8_to_jstring(env, error) : nullptr;
    env->CallVoidMethod(g_state_listener, g_state_mid, js_id, state, status, js_err);
    if (env->ExceptionCheck()) {
        env->ExceptionClear();
    }
    if (js_id != nullptr) env->DeleteLocalRef(js_id);
    if (js_err != nullptr) env->DeleteLocalRef(js_err);
    if (attached) {
        g_vm->DetachCurrentThread();
    }
}

static void native_set_model_state_listener(JNIEnv * env, jobject, jlong handle, jobject listener) {
    le_engine * engine = engine_from_handle(handle);
    std::lock_guard<std::recursive_mutex> lock(g_state_mu);
    if (g_state_listener != nullptr) {
        env->DeleteGlobalRef(g_state_listener);
        g_state_listener = nullptr;
        g_state_mid = nullptr;
    }
    if (listener != nullptr) {
        jclass cls = env->GetObjectClass(listener);
        g_state_mid = env->GetMethodID(cls, "onModelState", "(Ljava/lang/String;IILjava/lang/String;)V");
        env->DeleteLocalRef(cls);
        if (g_state_mid == nullptr) {
            if (env->ExceptionCheck()) env->ExceptionClear();
            le_engine_set_model_state_callback(engine, nullptr, nullptr);
            return;
        }
        g_state_listener = env->NewGlobalRef(listener);
        le_engine_set_model_state_callback(engine, jni_model_state_cb, nullptr);
    } else {
        le_engine_set_model_state_callback(engine, nullptr, nullptr);
    }
}

// synchronous load progress callback

struct JniProgress {
    jobject listener = nullptr; // global ref
    jmethodID on_progress = nullptr;
};

static void jni_progress_cb(const char * stage, float progress, void * user_data) {
    auto * ctx = (JniProgress *) user_data;
    bool attached = false;
    JNIEnv * env = current_env(attached);
    if (env == nullptr) {
        return;
    }
    const jstring js = utf8_to_jstring(env, stage != nullptr ? stage : "");
    env->CallVoidMethod(ctx->listener, ctx->on_progress, js, (jfloat) progress);
    if (env->ExceptionCheck()) {
        env->ExceptionClear();
    }
    if (js != nullptr) {
        env->DeleteLocalRef(js);
    }
    if (attached) {
        g_vm->DetachCurrentThread();
    }
}

struct LeRequestDeleter {
    void operator()(le_request * p) const {
        if (p != nullptr) {
            le_request_destroy(p);
        }
    }
};

struct LeLoadOpDeleter {
    void operator()(le_load_op * p) const {
        if (p != nullptr) {
            le_load_op_destroy(p);
        }
    }
};

struct JniLoadOp {
    jlong id = 0;
    le_engine * engine = nullptr;
    std::shared_ptr<le_load_op> op;

    std::mutex ready_mu;
    std::condition_variable ready_cv;
    bool ready = false;

    jobject progress_listener = nullptr; // global ref
    jmethodID progress_mid = nullptr;
    jobject done_listener = nullptr; // global ref
    jmethodID done_mid = nullptr;
};

// in-process requests

struct JniRequest {
    jlong id = 0;
    std::shared_ptr<le_request> req;

    std::mutex ready_mu;
    std::condition_variable ready_cv;
    bool ready = false;

    jobject listener = nullptr; // global ref, released on DONE
    jmethodID on_headers = nullptr;
    jmethodID on_data = nullptr;
    jmethodID on_done = nullptr;
    jmethodID on_error = nullptr;
    bool attached = false; // current worker thread was attached by us
};

static thread_local JniRequest * tls_callback_request = nullptr;

static void cleanup_request(jlong id) {
    std::shared_ptr<JniRequest> jr;
    {
        std::lock_guard<std::mutex> lock(g_maps_mu);
        auto it = g_requests.find(id);
        if (it == g_requests.end()) {
            return;
        }
        jr = it->second;
        g_requests.erase(it);
    }
    std::shared_ptr<le_request> req;
    {
        std::unique_lock<std::mutex> lock(jr->ready_mu);
        jr->ready_cv.wait(lock, [&jr]() { return jr->ready; });
        req = jr->req;
    }
    if (req) {
        le_request_cancel(req.get());
        le_request_wait(req.get(), -1);
    }
    if (jr->listener != nullptr) {
        bool attached = false;
        JNIEnv * env = current_env(attached);
        if (env != nullptr) {
            env->DeleteGlobalRef(jr->listener);
            jr->listener = nullptr;
        }
        if (attached) {
            g_vm->DetachCurrentThread();
        }
    }
    {
        std::lock_guard<std::mutex> lock(jr->ready_mu);
        jr->req.reset();
    }
    req.reset();
}

static void jni_event_cb(const le_event * ev, void * user_data) {
    auto * jr = (JniRequest *) user_data;
    if (jr == nullptr) {
        return;
    }

    tls_callback_request = jr;
    bool attached_now = false;
    JNIEnv * env = current_env(attached_now);
    if (attached_now) {
        jr->attached = true;
    }
    if (env != nullptr && jr->listener != nullptr) {
        switch (ev->type) {
            case LE_EVENT_HEADERS: {
                const jstring ct = ev->content_type ? utf8_to_jstring(env, ev->content_type) : nullptr;
                env->CallVoidMethod(jr->listener, jr->on_headers, ev->status, ct);
                if (ct != nullptr) env->DeleteLocalRef(ct);
                break;
            }
            case LE_EVENT_DATA: {
                const jsize len = (jsize) ev->data_len;
                jbyteArray arr = env->NewByteArray(len);
                if (arr != nullptr) {
                    if (len > 0) {
                        env->SetByteArrayRegion(arr, 0, len, reinterpret_cast<const jbyte *>(ev->data));
                    }
                    env->CallVoidMethod(jr->listener, jr->on_data, arr);
                    env->DeleteLocalRef(arr);
                }
                break;
            }
            case LE_EVENT_ERROR: {
                const std::string msg(ev->data ? ev->data : "", ev->data_len);
                const jstring js = utf8_to_jstring(env, msg);
                env->CallVoidMethod(jr->listener, jr->on_error, ev->status, js);
                if (js != nullptr) env->DeleteLocalRef(js);
                break;
            }
            case LE_EVENT_DONE: {
                env->CallVoidMethod(jr->listener, jr->on_done, ev->status, ev->canceled ? JNI_TRUE : JNI_FALSE);
                if (env->ExceptionCheck()) {
                    env->ExceptionClear();
                }
                if (jr->listener != nullptr) {
                    env->DeleteGlobalRef(jr->listener);
                    jr->listener = nullptr;
                }
                if (jr->attached) {
                    jr->attached = false;
                    g_vm->DetachCurrentThread();
                    env = nullptr;
                }
                const jlong id = jr->id;
                cleanup_push([id]() {
                    cleanup_request(id);
                });
                break;
            }
            default:
                break;
        }
        if (env != nullptr && env->ExceptionCheck()) {
            env->ExceptionClear();
        }
    }
    tls_callback_request = nullptr;
}

static jlong native_request(
        JNIEnv * env,
        jobject,
        jlong handle,
        jstring model_id,
        jstring path,
        jstring body,
        jobject listener) {
    if (listener == nullptr || path == nullptr || body == nullptr) {
        return 0;
    }

    jclass cls = env->GetObjectClass(listener);
    auto jr = std::make_shared<JniRequest>();
    jr->on_headers = env->GetMethodID(cls, "onHeaders", "(ILjava/lang/String;)V");
    jr->on_data    = env->GetMethodID(cls, "onData", "([B)V");
    jr->on_done    = env->GetMethodID(cls, "onDone", "(IZ)V");
    jr->on_error   = env->GetMethodID(cls, "onError", "(ILjava/lang/String;)V");
    env->DeleteLocalRef(cls);
    if (jr->on_headers == nullptr || jr->on_data == nullptr || jr->on_done == nullptr || jr->on_error == nullptr) {
        if (env->ExceptionCheck()) {
            env->ExceptionClear();
        }
        return 0;
    }

    jr->listener = env->NewGlobalRef(listener);
    jr->id = g_next_id.fetch_add(1);

    // register before submitting so an immediate DONE callback can find this entry
    {
        std::lock_guard<std::mutex> lock(g_maps_mu);
        g_requests[jr->id] = jr;
    }

    const std::string model = model_id != nullptr ? jstring_to_utf8(env, model_id) : std::string();
    const std::string p = jstring_to_utf8(env, path);
    const std::string b = jstring_to_utf8(env, body);

    le_request * req = le_engine_request(
            engine_from_handle(handle),
            model.empty() ? nullptr : model.c_str(),
            p.c_str(),
            b.c_str(),
            jni_event_cb,
            jr.get());

    if (req == nullptr) {
        {
            std::lock_guard<std::mutex> lock(g_maps_mu);
            g_requests.erase(jr->id);
        }
        if (jr->listener != nullptr) {
            env->DeleteGlobalRef(jr->listener);
            jr->listener = nullptr;
        }
        {
            std::lock_guard<std::mutex> lock(jr->ready_mu);
            jr->ready = true;
        }
        jr->ready_cv.notify_all();
        return 0;
    }

    std::shared_ptr<le_request> req_ptr(req, LeRequestDeleter{});
    {
        std::lock_guard<std::mutex> lock(jr->ready_mu);
        jr->req = std::move(req_ptr);
        jr->ready = true;
    }
    jr->ready_cv.notify_all();
    return jr->id;
}

static void native_request_cancel(JNIEnv *, jobject, jlong id) {
    std::shared_ptr<JniRequest> jr;
    {
        std::lock_guard<std::mutex> lock(g_maps_mu);
        auto it = g_requests.find(id);
        if (it == g_requests.end()) {
            return;
        }
        jr = it->second;
    }
    std::shared_ptr<le_request> req;
    {
        std::unique_lock<std::mutex> lock(jr->ready_mu);
        jr->ready_cv.wait(lock, [&jr]() { return jr->ready; });
        req = jr->req;
    }
    if (req) {
        le_request_cancel(req.get());
    }
}

static jint native_request_wait(JNIEnv *, jobject, jlong id, jint timeout_ms) {
    std::shared_ptr<JniRequest> jr;
    {
        std::lock_guard<std::mutex> lock(g_maps_mu);
        auto it = g_requests.find(id);
        if (it == g_requests.end()) {
            return LE_OK; // already completed and auto-released
        }
        jr = it->second;
    }
    std::shared_ptr<le_request> req;
    {
        std::unique_lock<std::mutex> lock(jr->ready_mu);
        jr->ready_cv.wait(lock, [&jr]() { return jr->ready; });
        req = jr->req;
    }
    if (!req) {
        return LE_OK;
    }
    return (jint) le_request_wait(req.get(), timeout_ms);
}

static void native_request_destroy(JNIEnv * env, jobject, jlong id) {
    std::shared_ptr<JniRequest> jr;
    {
        std::lock_guard<std::mutex> lock(g_maps_mu);
        auto it = g_requests.find(id);
        if (it == g_requests.end()) {
            return;
        }
        jr = it->second;
        if (tls_callback_request == jr.get()) {
            // called from inside this request's callback: only cancel, cleanup runs after DONE
            std::shared_ptr<le_request> req;
            {
                std::lock_guard<std::mutex> lock(jr->ready_mu);
                req = jr->req;
            }
            if (req) {
                le_request_cancel(req.get());
            }
            return;
        }
        g_requests.erase(it);
    }

    std::shared_ptr<le_request> req;
    {
        std::unique_lock<std::mutex> lock(jr->ready_mu);
        jr->ready_cv.wait(lock, [&jr]() { return jr->ready; });
        req = jr->req;
    }
    if (req) {
        le_request_cancel(req.get());
        le_request_wait(req.get(), -1);
    }
    if (jr->listener != nullptr) {
        env->DeleteGlobalRef(jr->listener);
        jr->listener = nullptr;
    }
    {
        std::lock_guard<std::mutex> lock(jr->ready_mu);
        jr->req.reset();
    }
    req.reset();
}

static void cleanup_load_op(jlong id) {
    std::shared_ptr<JniLoadOp> jl;
    {
        std::lock_guard<std::mutex> lock(g_maps_mu);
        auto it = g_loads.find(id);
        if (it == g_loads.end()) {
            return;
        }
        jl = it->second;
        g_loads.erase(it);
    }
    std::shared_ptr<le_load_op> op;
    {
        std::unique_lock<std::mutex> lock(jl->ready_mu);
        jl->ready_cv.wait(lock, [&jl]() { return jl->ready; });
        op = jl->op;
        jl->op.reset();
    }
    if (op) {
        le_load_op_wait(op.get(), -1);
    }
    bool attached = false;
    JNIEnv * env = current_env(attached);
    if (env != nullptr) {
        if (jl->progress_listener != nullptr) {
            env->DeleteGlobalRef(jl->progress_listener);
            jl->progress_listener = nullptr;
        }
        if (jl->done_listener != nullptr) {
            env->DeleteGlobalRef(jl->done_listener);
            jl->done_listener = nullptr;
        }
    }
    if (attached) {
        g_vm->DetachCurrentThread();
    }
    op.reset();
}

static void jni_load_progress_cb(const char * stage, float progress, void * user_data) {
    auto * jl = (JniLoadOp *) user_data;
    if (jl == nullptr || jl->progress_listener == nullptr) {
        return;
    }
    bool attached = false;
    JNIEnv * env = current_env(attached);
    if (env == nullptr) {
        return;
    }
    const jstring js = utf8_to_jstring(env, stage != nullptr ? stage : "");
    env->CallVoidMethod(jl->progress_listener, jl->progress_mid, js, (jfloat) progress);
    if (env->ExceptionCheck()) {
        env->ExceptionClear();
    }
    if (js != nullptr) env->DeleteLocalRef(js);
    if (attached) {
        g_vm->DetachCurrentThread();
    }
}

static void jni_load_done_cb(int status, const char * error, void * user_data) {
    auto * jl = (JniLoadOp *) user_data;
    if (jl == nullptr) {
        return;
    }
    bool attached = false;
    JNIEnv * env = current_env(attached);
    if (env != nullptr && jl->done_listener != nullptr) {
        const jstring js_err = error != nullptr ? utf8_to_jstring(env, error) : nullptr;
        env->CallVoidMethod(jl->done_listener, jl->done_mid, status, js_err);
        if (env->ExceptionCheck()) {
            env->ExceptionClear();
        }
        if (js_err != nullptr) env->DeleteLocalRef(js_err);
    }
    if (attached) {
        g_vm->DetachCurrentThread();
    }
    const jlong id = jl->id;
    cleanup_push([id]() {
        cleanup_load_op(id);
    });
}

static jlong native_load_model_async(
        JNIEnv * env,
        jobject,
        jlong handle,
        jstring config_json,
        jobject progress_listener,
        jobject done_listener) {
    if (config_json == nullptr || done_listener == nullptr) {
        return 0;
    }

    auto jl = std::make_shared<JniLoadOp>();
    jl->engine = engine_from_handle(handle);
    jl->id = g_next_id.fetch_add(1);

    if (progress_listener != nullptr) {
        jclass cls = env->GetObjectClass(progress_listener);
        jl->progress_mid = env->GetMethodID(cls, "onProgress", "(Ljava/lang/String;F)V");
        env->DeleteLocalRef(cls);
        if (jl->progress_mid == nullptr) {
            if (env->ExceptionCheck()) env->ExceptionClear();
            return 0;
        }
        jl->progress_listener = env->NewGlobalRef(progress_listener);
    }

    {
        jclass cls = env->GetObjectClass(done_listener);
        jl->done_mid = env->GetMethodID(cls, "onLoadDone", "(ILjava/lang/String;)V");
        env->DeleteLocalRef(cls);
        if (jl->done_mid == nullptr) {
            if (env->ExceptionCheck()) env->ExceptionClear();
            if (jl->progress_listener != nullptr) {
                env->DeleteGlobalRef(jl->progress_listener);
            }
            return 0;
        }
        jl->done_listener = env->NewGlobalRef(done_listener);
    }

    {
        std::lock_guard<std::mutex> lock(g_maps_mu);
        g_loads[jl->id] = jl;
    }

    const std::string cfg = jstring_to_utf8(env, config_json);
    le_load_op * op = le_engine_load_model_async(
            jl->engine,
            cfg.c_str(),
            progress_listener != nullptr ? jni_load_progress_cb : nullptr,
            jl.get(),
            jni_load_done_cb,
            jl.get());

    if (op == nullptr) {
        {
            std::lock_guard<std::mutex> lock(g_maps_mu);
            g_loads.erase(jl->id);
        }
        if (jl->progress_listener != nullptr) {
            env->DeleteGlobalRef(jl->progress_listener);
            jl->progress_listener = nullptr;
        }
        if (jl->done_listener != nullptr) {
            env->DeleteGlobalRef(jl->done_listener);
            jl->done_listener = nullptr;
        }
        return 0;
    }

    {
        std::lock_guard<std::mutex> lock(jl->ready_mu);
        jl->op = std::shared_ptr<le_load_op>(op, LeLoadOpDeleter{});
        jl->ready = true;
    }
    jl->ready_cv.notify_all();
    return jl->id;
}

static void native_load_op_cancel(JNIEnv *, jobject, jlong id) {
    std::shared_ptr<JniLoadOp> jl;
    {
        std::lock_guard<std::mutex> lock(g_maps_mu);
        auto it = g_loads.find(id);
        if (it == g_loads.end()) {
            return;
        }
        jl = it->second;
    }
    std::shared_ptr<le_load_op> op;
    {
        std::unique_lock<std::mutex> lock(jl->ready_mu);
        jl->ready_cv.wait(lock, [&jl]() { return jl->ready; });
        op = jl->op;
    }
    if (op) {
        le_load_op_cancel(op.get());
    }
}

static jint native_load_op_wait(JNIEnv *, jobject, jlong id, jint timeout_ms) {
    std::shared_ptr<JniLoadOp> jl;
    {
        std::lock_guard<std::mutex> lock(g_maps_mu);
        auto it = g_loads.find(id);
        if (it == g_loads.end()) {
            return LE_OK;
        }
        jl = it->second;
    }
    std::shared_ptr<le_load_op> op;
    {
        std::unique_lock<std::mutex> lock(jl->ready_mu);
        jl->ready_cv.wait(lock, [&jl]() { return jl->ready; });
        op = jl->op;
    }
    if (!op) {
        return LE_OK;
    }
    return (jint) le_load_op_wait(op.get(), timeout_ms);
}

// engine lifetime, sync load, unload, info

static jlong native_create(JNIEnv * env, jobject, jint verbosity, jboolean log_to_stderr, jint request_threads) {
    (void) env;
    le_engine_config cfg = {};
    cfg.struct_size = sizeof(cfg);
    cfg.verbosity = verbosity;
    cfg.log_to_stderr = log_to_stderr ? 1 : 0;
    cfg.log_cb = jni_log_cb;
    cfg.log_user_data = nullptr;
    cfg.request_threads = request_threads;
    return (jlong) (intptr_t) le_engine_create(&cfg);
}

static void drain_load_ops(JNIEnv * env, le_engine * engine) {
    std::vector<std::shared_ptr<JniLoadOp>> ops;
    {
        std::lock_guard<std::mutex> lock(g_maps_mu);
        for (auto it = g_loads.begin(); it != g_loads.end();) {
            if (it->second->engine == engine) {
                ops.push_back(it->second);
                it = g_loads.erase(it);
            } else {
                ++it;
            }
        }
    }
    for (auto & jl : ops) {
        std::shared_ptr<le_load_op> op;
        {
            std::unique_lock<std::mutex> lock(jl->ready_mu);
            jl->ready_cv.wait(lock, [&jl]() { return jl->ready; });
            op = jl->op;
            jl->op.reset();
        }
        if (op) {
            le_load_op_cancel(op.get());
            le_load_op_wait(op.get(), -1);
        }
        if (jl->progress_listener != nullptr) {
            env->DeleteGlobalRef(jl->progress_listener);
            jl->progress_listener = nullptr;
        }
        if (jl->done_listener != nullptr) {
            env->DeleteGlobalRef(jl->done_listener);
            jl->done_listener = nullptr;
        }
        op.reset();
    }
}

static void native_destroy(JNIEnv * env, jobject, jlong handle) {
    le_engine * engine = engine_from_handle(handle);
    drain_load_ops(env, engine);
    le_engine_destroy(engine);
    std::lock_guard<std::recursive_mutex> lock(g_state_mu);
    if (g_state_listener != nullptr) {
        env->DeleteGlobalRef(g_state_listener);
        g_state_listener = nullptr;
        g_state_mid = nullptr;
    }
}

static jstring native_load_model(JNIEnv * env, jobject, jlong handle, jstring config_json, jobject listener) {
    const std::string cfg = jstring_to_utf8(env, config_json);

    JniProgress ctx;
    if (listener != nullptr) {
        jclass cls = env->GetObjectClass(listener);
        ctx.on_progress = env->GetMethodID(cls, "onProgress", "(Ljava/lang/String;F)V");
        env->DeleteLocalRef(cls);
        if (ctx.on_progress == nullptr) {
            if (env->ExceptionCheck()) env->ExceptionClear();
            return utf8_to_jstring(env, "ProgressListener.onProgress not found");
        }
        ctx.listener = env->NewGlobalRef(listener);
    }

    char err[4096] = {0};
    const int rc = le_engine_load_model(
            engine_from_handle(handle),
            cfg.c_str(),
            listener != nullptr ? jni_progress_cb : nullptr,
            listener != nullptr ? &ctx : nullptr,
            err,
            sizeof(err));

    if (ctx.listener != nullptr) {
        env->DeleteGlobalRef(ctx.listener);
    }

    if (rc != LE_OK) {
        std::string msg = err[0] != '\0' ? err : ("load failed with status " + std::to_string(rc));
        return utf8_to_jstring(env, msg);
    }
    return nullptr;
}

static jint native_unload_model(JNIEnv * env, jobject, jlong handle, jstring model_id) {
    const std::string id = jstring_to_utf8(env, model_id);
    return (jint) le_engine_unload_model(engine_from_handle(handle), id.c_str());
}

static jstring native_get_model_info(JNIEnv * env, jobject, jlong handle, jstring model_id) {
    const std::string id = jstring_to_utf8(env, model_id);
    size_t sz = 4096;
    std::string buf(sz, '\0');
    int rc = le_engine_get_model_info(engine_from_handle(handle), id.c_str(), buf.data(), &sz);
    if (rc == LE_ERROR_BUFFER_TOO_SMALL) {
        buf.resize(sz);
        rc = le_engine_get_model_info(engine_from_handle(handle), id.c_str(), buf.data(), &sz);
    }
    if (rc != LE_OK) {
        return nullptr;
    }
    return utf8_to_jstring(env, buf.c_str());
}

static jstring native_list_models(JNIEnv * env, jobject, jlong handle) {
    size_t sz = 4096;
    std::string buf(sz, '\0');
    int rc = le_engine_list_models(engine_from_handle(handle), buf.data(), &sz);
    if (rc == LE_ERROR_BUFFER_TOO_SMALL) {
        buf.resize(sz);
        rc = le_engine_list_models(engine_from_handle(handle), buf.data(), &sz);
    }
    if (rc != LE_OK) {
        return nullptr;
    }
    return utf8_to_jstring(env, buf.c_str());
}

static jstring native_list_devices(JNIEnv * env, jobject, jlong handle) {
    size_t sz = 2048;
    std::string buf(sz, '\0');
    int rc = le_engine_list_devices(engine_from_handle(handle), buf.data(), &sz);
    if (rc == LE_ERROR_BUFFER_TOO_SMALL) {
        buf.resize(sz);
        rc = le_engine_list_devices(engine_from_handle(handle), buf.data(), &sz);
    }
    if (rc != LE_OK) {
        return nullptr;
    }
    return utf8_to_jstring(env, buf.c_str());
}

// HTTP frontend

static jstring native_http_start(JNIEnv * env, jobject, jlong handle, jstring config_json) {
    const std::string cfg = config_json != nullptr ? jstring_to_utf8(env, config_json) : std::string();
    char err[2048] = {0};
    const int rc = le_engine_http_start(engine_from_handle(handle), cfg.c_str(), err, sizeof(err));
    if (rc != LE_OK) {
        return utf8_to_jstring(env, err[0] != '\0' ? err : ("http start failed with status " + std::to_string(rc)));
    }
    return nullptr;
}

static void native_http_stop(JNIEnv *, jobject, jlong handle) {
    le_engine_http_stop(engine_from_handle(handle));
}

static jstring native_http_get_info(JNIEnv * env, jobject, jlong handle) {
    size_t sz = 2048;
    std::string buf(sz, '\0');
    int rc = le_engine_http_get_info(engine_from_handle(handle), buf.data(), &sz);
    if (rc == LE_ERROR_BUFFER_TOO_SMALL) {
        buf.resize(sz);
        rc = le_engine_http_get_info(engine_from_handle(handle), buf.data(), &sz);
    }
    if (rc != LE_OK) {
        return nullptr;
    }
    return utf8_to_jstring(env, buf.c_str());
}

static jboolean native_set_hexagon_lib_dir(JNIEnv * env, jobject, jstring path) {
    if (path == nullptr) {
        return JNI_FALSE;
    }
    const std::string p = jstring_to_utf8(env, path);
#ifdef _WIN32
    return _putenv_s("GGML_HEXAGON_LIBHTP_DIR", p.c_str()) == 0 ? JNI_TRUE : JNI_FALSE;
#else
    return setenv("GGML_HEXAGON_LIBHTP_DIR", p.c_str(), 1) == 0 ? JNI_TRUE : JNI_FALSE;
#endif
}

static const JNINativeMethod g_methods[] = {
    {"nativeCreate",         "(IZI)J",                                                                     (void *) native_create},
    {"nativeDestroy",        "(J)V",                                                                       (void *) native_destroy},
    {"nativeLoadModel",      "(JLjava/lang/String;Lcom/ggml/llama/embed/ProgressListener;)Ljava/lang/String;", (void *) native_load_model},
    {"nativeLoadModelAsync", "(JLjava/lang/String;Lcom/ggml/llama/embed/ProgressListener;Lcom/ggml/llama/embed/LoadDoneListener;)J", (void *) native_load_model_async},
    {"nativeLoadOpCancel",   "(J)V",                                                                       (void *) native_load_op_cancel},
    {"nativeLoadOpWait",     "(JI)I",                                                                      (void *) native_load_op_wait},
    {"nativeUnloadModel",    "(JLjava/lang/String;)I",                                                      (void *) native_unload_model},
    {"nativeGetModelInfo",   "(JLjava/lang/String;)Ljava/lang/String;",                                     (void *) native_get_model_info},
    {"nativeListModels",     "(J)Ljava/lang/String;",                                                       (void *) native_list_models},
    {"nativeListDevices",    "(J)Ljava/lang/String;",                                                       (void *) native_list_devices},
    {"nativeSetModelStateListener", "(JLcom/ggml/llama/embed/NativeModelStateCallback;)V",                 (void *) native_set_model_state_listener},
    {"nativeRequest",        "(JLjava/lang/String;Ljava/lang/String;Ljava/lang/String;Lcom/ggml/llama/embed/RequestListener;)J", (void *) native_request},
    {"nativeRequestCancel",  "(J)V",                                                                       (void *) native_request_cancel},
    {"nativeRequestWait",    "(JI)I",                                                                      (void *) native_request_wait},
    {"nativeRequestDestroy", "(J)V",                                                                       (void *) native_request_destroy},
    {"nativeHttpStart",      "(JLjava/lang/String;)Ljava/lang/String;",                                     (void *) native_http_start},
    {"nativeHttpStop",       "(J)V",                                                                       (void *) native_http_stop},
    {"nativeHttpGetInfo",    "(J)Ljava/lang/String;",                                                       (void *) native_http_get_info},
    {"nativeSetHexagonLibDir", "(Ljava/lang/String;)Z",                                                     (void *) native_set_hexagon_lib_dir},
};

} // namespace

extern "C" JNIEXPORT jint JNICALL JNI_OnLoad(JavaVM * vm, void * reserved) {
    (void) reserved;
    g_vm = vm;
    JNIEnv * env = nullptr;
    if (vm->GetEnv((void **) &env, JNI_VERSION_1_6) != JNI_OK) {
        return JNI_ERR;
    }
    jclass cls = env->FindClass("com/ggml/llama/embed/NativeBridge");
    if (cls == nullptr) {
        JNI_LOGE("FindClass NativeBridge failed");
        return JNI_ERR;
    }
    const jint rc = env->RegisterNatives(cls, g_methods, (jint) (sizeof(g_methods) / sizeof(g_methods[0])));
    env->DeleteLocalRef(cls);
    if (rc != JNI_OK) {
        JNI_LOGE("RegisterNatives failed: %d", (int) rc);
        return JNI_ERR;
    }
    g_cleanup_thread = std::thread(cleanup_loop);
    g_cleanup_thread.detach();
    return JNI_VERSION_1_6;
}
