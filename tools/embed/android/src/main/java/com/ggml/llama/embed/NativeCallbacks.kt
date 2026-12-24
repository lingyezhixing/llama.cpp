package com.ggml.llama.embed

internal fun interface NativeModelStateCallback {
    fun onModelState(modelId: String, state: Int, status: Int, error: String?)
}

internal fun interface LoadDoneListener {
    fun onLoadDone(status: Int, error: String?)
}
