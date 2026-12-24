package com.ggml.llama.embed

/**
 * Handle for an in-process request started by LlamaEngine.request()/chatStream().
 *
 * Native resources are released automatically when the request reaches DONE. close() and cancel()
 * remain safe to call after completion; close() only releases early if the request is still
 * running, and may only cancel when called from inside a RequestListener callback.
 */
class LlamaRequest internal constructor(private val id: Long) : AutoCloseable {
    fun cancel() {
        NativeBridge.nativeRequestCancel(id)
    }

    /** Blocks until DONE. timeoutMs < 0 waits forever. Returns false on timeout. */
    fun await(timeoutMs: Long = -1): Boolean {
        val t = if (timeoutMs < 0) -1 else timeoutMs.coerceAtMost(Int.MAX_VALUE.toLong()).toInt()
        return NativeBridge.nativeRequestWait(id, t) == 0
    }

    override fun close() {
        NativeBridge.nativeRequestDestroy(id)
    }
}

/** Handle for an asynchronous model load started by LlamaEngine.loadModelAsync(). */
class LlamaLoad internal constructor(private val id: Long) {
    fun cancel() {
        NativeBridge.nativeLoadOpCancel(id)
    }

    /** Blocks until the load finishes. timeoutMs < 0 waits forever. Returns false on timeout. */
    fun await(timeoutMs: Long = -1): Boolean {
        val t = if (timeoutMs < 0) -1 else timeoutMs.coerceAtMost(Int.MAX_VALUE.toLong()).toInt()
        return NativeBridge.nativeLoadOpWait(id, t) == 0
    }
}
