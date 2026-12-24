// JNI bridge between the Android/Kotlin API and the embed C ABI.

#include "embed.h"

#include <jni.h>

#include <cstdint>
#include <cstdio>
#include <cstring>
#include <string>

#ifdef __ANDROID__
#include <android/log.h>
#define JNI_LOGE(...) __android_log_print(ANDROID_LOG_ERROR, "llama-embed", __VA_ARGS__)
#else
#define JNI_LOGE(...) std::fprintf(stderr, __VA_ARGS__)
#endif

namespace {

static JavaVM * g_vm = nullptr;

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
    const jint rc = g_vm->GetEnv(reinterpret_cast<void **>(&env), JNI_VERSION_1_6);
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
    const jstring js = utf8_to_jstring(env, stage ? stage : "");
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

struct JniRequest {
    le_request * req = nullptr;
    jobject listener = nullptr; // global ref, released on DONE
    jmethodID on_headers = nullptr;
    jmethodID on_data = nullptr;
    jmethodID on_done = nullptr;
    jmethodID on_error = nullptr;
    bool attached = false; // current worker thread was attached by us
};

static void jni_event_cb(const le_event * ev, void * user_data) {
    auto * jr = (JniRequest *) user_data;
    bool attached_now = false;
    JNIEnv * env = current_env(attached_now);
    if (attached_now) {
        jr->attached = true;
    }
    if (env == nullptr || jr->listener == nullptr) {
        return;
    }

    switch (ev->type) {
        case LE_EVENT_HEADERS: {
            const jstring ct = ev->content_type ? utf8_to_jstring(env, ev->content_type) : nullptr;
            env->CallVoidMethod(jr->listener, jr->on_headers, ev->status, ct);
            if (ct != nullptr) {
                env->DeleteLocalRef(ct);
            }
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
            if (js != nullptr) {
                env->DeleteLocalRef(js);
            }
            break;
        }
        case LE_EVENT_DONE: {
            env->CallVoidMethod(jr->listener, jr->on_done, ev->status, ev->canceled ? JNI_TRUE : JNI_FALSE);
            break;
        }
        default:
            break;
    }

    if (env->ExceptionCheck()) {
        env->ExceptionClear();
    }

    if (ev->type == LE_EVENT_DONE && jr->listener != nullptr) {
        env->DeleteGlobalRef(jr->listener);
        jr->listener = nullptr;
        if (jr->attached) {
            jr->attached = false;
            g_vm->DetachCurrentThread();
        }
    }
}

static le_engine * engine_from_handle(jlong handle) {
    return reinterpret_cast<le_engine *>((intptr_t) handle);
}

// native methods

static jlong native_create(JNIEnv * env, jobject, jint verbosity, jboolean log_to_stderr) {
    (void) env;
    le_engine_config cfg = {};
    cfg.struct_size = sizeof(cfg);
    cfg.verbosity = verbosity;
    cfg.log_to_stderr = log_to_stderr ? 1 : 0;
    return (jlong) (intptr_t) le_engine_create(&cfg);
}

static void native_destroy(JNIEnv * env, jobject, jlong handle) {
    (void) env;
    le_engine_destroy(engine_from_handle(handle));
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
    auto * jr = new JniRequest();
    jr->on_headers = env->GetMethodID(cls, "onHeaders", "(ILjava/lang/String;)V");
    jr->on_data    = env->GetMethodID(cls, "onData", "([B)V");
    jr->on_done    = env->GetMethodID(cls, "onDone", "(IZ)V");
    jr->on_error   = env->GetMethodID(cls, "onError", "(ILjava/lang/String;)V");
    env->DeleteLocalRef(cls);
    if (jr->on_headers == nullptr || jr->on_data == nullptr || jr->on_done == nullptr || jr->on_error == nullptr) {
        if (env->ExceptionCheck()) {
            env->ExceptionClear();
        }
        delete jr;
        return 0;
    }

    jr->listener = env->NewGlobalRef(listener);

    const std::string model = model_id != nullptr ? jstring_to_utf8(env, model_id) : std::string();
    const std::string p = jstring_to_utf8(env, path);
    const std::string b = jstring_to_utf8(env, body);

    le_request * req = le_engine_request(
            engine_from_handle(handle),
            model.empty() ? nullptr : model.c_str(),
            p.c_str(),
            b.c_str(),
            jni_event_cb,
            jr);
    if (req == nullptr) {
        env->DeleteGlobalRef(jr->listener);
        delete jr;
        return 0;
    }
    jr->req = req;
    return (jlong) (intptr_t) jr;
}

static void native_request_cancel(JNIEnv *, jobject, jlong handle) {
    auto * jr = reinterpret_cast<JniRequest *>((intptr_t) handle);
    if (jr != nullptr) {
        le_request_cancel(jr->req);
    }
}

static jint native_request_wait(JNIEnv *, jobject, jlong handle, jint timeout_ms) {
    auto * jr = reinterpret_cast<JniRequest *>((intptr_t) handle);
    if (jr == nullptr) {
        return LE_ERROR_INVALID_ARGUMENT;
    }
    return (jint) le_request_wait(jr->req, timeout_ms);
}

static void native_request_destroy(JNIEnv * env, jobject, jlong handle) {
    auto * jr = reinterpret_cast<JniRequest *>((intptr_t) handle);
    if (jr == nullptr) {
        return;
    }
    le_request_destroy(jr->req);
    if (jr->listener != nullptr) {
        env->DeleteGlobalRef(jr->listener);
        jr->listener = nullptr;
    }
    delete jr;
}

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

static const JNINativeMethod g_methods[] = {
    {"nativeCreate",         "(IZ)J",                                                                    (void *) native_create},
    {"nativeDestroy",        "(J)V",                                                                     (void *) native_destroy},
    {"nativeLoadModel",      "(JLjava/lang/String;Lcom/ggml/llama/embed/ProgressListener;)Ljava/lang/String;", (void *) native_load_model},
    {"nativeUnloadModel",    "(JLjava/lang/String;)I",                                                    (void *) native_unload_model},
    {"nativeGetModelInfo",   "(JLjava/lang/String;)Ljava/lang/String;",                                   (void *) native_get_model_info},
    {"nativeListModels",     "(J)Ljava/lang/String;",                                                     (void *) native_list_models},
    {"nativeRequest",        "(JLjava/lang/String;Ljava/lang/String;Ljava/lang/String;Lcom/ggml/llama/embed/RequestListener;)J", (void *) native_request},
    {"nativeRequestCancel",  "(J)V",                                                                     (void *) native_request_cancel},
    {"nativeRequestWait",    "(JI)I",                                                                    (void *) native_request_wait},
    {"nativeRequestDestroy", "(J)V",                                                                     (void *) native_request_destroy},
    {"nativeHttpStart",      "(JLjava/lang/String;)Ljava/lang/String;",                                   (void *) native_http_start},
    {"nativeHttpStop",       "(J)V",                                                                     (void *) native_http_stop},
    {"nativeHttpGetInfo",    "(J)Ljava/lang/String;",                                                     (void *) native_http_get_info},
};

} // namespace

extern "C" JNIEXPORT jint JNICALL JNI_OnLoad(JavaVM * vm, void * reserved) {
    (void) reserved;
    g_vm = vm;
    JNIEnv * env = nullptr;
    if (vm->GetEnv(reinterpret_cast<void **>(&env), JNI_VERSION_1_6) != JNI_OK) {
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
    return JNI_VERSION_1_6;
}
