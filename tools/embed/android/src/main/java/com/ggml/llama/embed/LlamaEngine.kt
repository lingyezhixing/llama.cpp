package com.ggml.llama.embed

import java.util.concurrent.atomic.AtomicBoolean

class LlamaException(message: String) : RuntimeException(message)

fun interface ProgressListener {
    fun onProgress(stage: String, progress: Float)
}

/**
 * Receives events for one in-process request. Callbacks run on the native request thread
 * (not the Android main thread).
 */
interface RequestListener {
    fun onHeaders(status: Int, contentType: String?)
    fun onData(data: ByteArray)
    fun onDone(status: Int, canceled: Boolean)
    fun onError(status: Int, message: String)
}

/**
 * Process-internal llama.cpp engine. Only one engine may exist per process; create it once
 * (for example in Application.onCreate) and close it when the process no longer needs it.
 *
 * Loading, unloading and awaiting requests block the calling thread; call them off the main thread.
 */
class LlamaEngine private constructor(private val handle: Long) : AutoCloseable {
    private val closed = AtomicBoolean(false)

    private fun checkOpen() {
        if (closed.get()) {
            throw IllegalStateException("engine is closed")
        }
    }

    /**
     * Load a model from a JSON config. Throws LlamaException on failure.
     * Config fields are documented in tools/embed/embed.h.
     */
    fun loadModel(configJson: String, listener: ProgressListener? = null) {
        checkOpen()
        val err = NativeBridge.nativeLoadModel(handle, configJson, listener)
        if (err != null) {
            throw LlamaException(err)
        }
    }

    /** Returns true when the model was unloaded, false when no such model id is loaded. */
    fun unloadModel(modelId: String): Boolean {
        checkOpen()
        return NativeBridge.nativeUnloadModel(handle, modelId) == 0
    }

    /** Model info as JSON, or null when not loaded. */
    fun getModelInfo(modelId: String): String? {
        checkOpen()
        return NativeBridge.nativeGetModelInfo(handle, modelId)
    }

    /** JSON array of loaded models: [{"id":..., "state":...}]. */
    fun listModels(): String {
        checkOpen()
        return NativeBridge.nativeListModels(handle) ?: "[]"
    }

    /**
     * Submit an in-process request using a llama-server route path and JSON body.
     * modelId may be null when exactly one model is loaded.
     */
    fun request(
        modelId: String?,
        path: String,
        body: String,
        listener: RequestListener
    ): LlamaRequest {
        checkOpen()
        val req = NativeBridge.nativeRequest(handle, modelId, path, body, listener)
        if (req == 0L) {
            throw LlamaException("failed to create request")
        }
        return LlamaRequest(req)
    }

    /** Convenience wrapper for POST /v1/chat/completions. */
    fun chat(modelId: String?, bodyJson: String, listener: RequestListener): LlamaRequest {
        return request(modelId, "/v1/chat/completions", bodyJson, listener)
    }

    /**
     * Start the optional HTTP frontend. Config JSON fields: host, port (0 = ephemeral),
     * api_key, cors_origins. Read the bound port with httpInfo().
     */
    fun startHttp(configJson: String = "{}") {
        checkOpen()
        val err = NativeBridge.nativeHttpStart(handle, configJson)
        if (err != null) {
            throw LlamaException(err)
        }
    }

    fun stopHttp() {
        checkOpen()
        NativeBridge.nativeHttpStop(handle)
    }

    /** HTTP frontend status JSON, or null when stopped: {"running":...,"host":...,"port":...,"url":...}. */
    fun httpInfo(): String? {
        checkOpen()
        return NativeBridge.nativeHttpGetInfo(handle)
    }

    override fun close() {
        if (closed.compareAndSet(false, true)) {
            NativeBridge.nativeDestroy(handle)
        }
    }

    companion object {
        fun create(verbosity: Int = 3, logToStderr: Boolean = false): LlamaEngine {
            val handle = NativeBridge.nativeCreate(verbosity, logToStderr)
            if (handle == 0L) {
                throw LlamaException("failed to create engine (only one engine per process is allowed)")
            }
            return LlamaEngine(handle)
        }
    }
}
