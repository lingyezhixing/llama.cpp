package com.ggml.llama.embed

internal object NativeBridge {
    init {
        System.loadLibrary("llama_embed")
    }

    external fun nativeCreate(verbosity: Int, logToStderr: Boolean): Long
    external fun nativeDestroy(engine: Long)

    external fun nativeLoadModel(engine: Long, configJson: String, listener: ProgressListener?): String?
    external fun nativeUnloadModel(engine: Long, modelId: String): Int
    external fun nativeGetModelInfo(engine: Long, modelId: String): String?
    external fun nativeListModels(engine: Long): String?

    external fun nativeRequest(
        engine: Long,
        modelId: String?,
        path: String,
        body: String,
        listener: RequestListener
    ): Long

    external fun nativeRequestCancel(request: Long)
    external fun nativeRequestWait(request: Long, timeoutMs: Int): Int
    external fun nativeRequestDestroy(request: Long)

    external fun nativeHttpStart(engine: Long, configJson: String): String?
    external fun nativeHttpStop(engine: Long)
    external fun nativeHttpGetInfo(engine: Long): String?
}
