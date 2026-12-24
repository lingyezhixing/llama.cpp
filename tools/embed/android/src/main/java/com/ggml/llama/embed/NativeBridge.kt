package com.ggml.llama.embed

internal object NativeBridge {
    init {
        System.loadLibrary("llama_embed")
    }

    external fun nativeCreate(verbosity: Int, logToStderr: Boolean, requestThreads: Int): Long
    external fun nativeDestroy(engine: Long)

    external fun nativeLoadModel(engine: Long, configJson: String, listener: ProgressListener?): String?
    external fun nativeLoadModelAsync(
        engine: Long,
        configJson: String,
        listener: ProgressListener?,
        doneListener: LoadDoneListener
    ): Long
    external fun nativeLoadOpCancel(load: Long)
    external fun nativeLoadOpWait(load: Long, timeoutMs: Int): Int

    external fun nativeUnloadModel(engine: Long, modelId: String): Int
    external fun nativeGetModelInfo(engine: Long, modelId: String): String?
    external fun nativeListModels(engine: Long): String?
    external fun nativeListDevices(engine: Long): String?

    external fun nativeSetModelStateListener(engine: Long, listener: NativeModelStateCallback?)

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

    external fun nativeSetHexagonLibDir(path: String): Boolean
}
