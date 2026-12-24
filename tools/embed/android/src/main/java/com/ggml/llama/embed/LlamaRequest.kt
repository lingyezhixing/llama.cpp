package com.ggml.llama.embed

import java.util.concurrent.atomic.AtomicLong

/**
 * Handle for an in-process request started by LlamaEngine.request().
 *
 * Call close() when finished (normally after RequestListener.onDone). Do not call close() from
 * inside the listener callbacks.
 */
class LlamaRequest internal constructor(handle: Long) : AutoCloseable {
    private val handle = AtomicLong(handle)
    private val lock = Any()

    fun cancel() {
        synchronized(lock) {
            val h = handle.get()
            if (h != 0L) {
                NativeBridge.nativeRequestCancel(h)
            }
        }
    }

    /** Blocks until DONE. timeoutMs < 0 waits forever. Returns false on timeout. */
    fun await(timeoutMs: Long = -1): Boolean {
        val h = handle.get()
        if (h == 0L) {
            return true
        }
        val t = if (timeoutMs < 0) -1 else timeoutMs.coerceAtMost(Int.MAX_VALUE.toLong()).toInt()
        return NativeBridge.nativeRequestWait(h, t) == 0
    }

    override fun close() {
        synchronized(lock) {
            val h = handle.getAndSet(0L)
            if (h != 0L) {
                NativeBridge.nativeRequestDestroy(h)
            }
        }
    }
}
