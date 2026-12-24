package com.ggml.llama.embed

import android.content.Context
import android.os.Build
import kotlinx.coroutines.CancellableContinuation
import kotlinx.coroutines.channels.awaitClose
import kotlinx.coroutines.flow.Flow
import kotlinx.coroutines.flow.MutableStateFlow
import kotlinx.coroutines.flow.StateFlow
import kotlinx.coroutines.flow.asStateFlow
import kotlinx.coroutines.flow.channelFlow
import kotlinx.coroutines.flow.collect
import kotlinx.coroutines.flow.update
import kotlinx.coroutines.suspendCancellableCoroutine
import java.io.File
import java.util.concurrent.CopyOnWriteArrayList
import java.util.concurrent.atomic.AtomicBoolean
import java.util.concurrent.atomic.AtomicReference
import kotlin.coroutines.resume
import kotlin.coroutines.resumeWithException

class LlamaException(message: String) : RuntimeException(message)

fun interface ProgressListener {
    fun onProgress(stage: String, progress: Float)
}

/**
 * Receives events for one in-process request. Callbacks run on a native request worker thread
 * (not the Android main thread).
 */
interface RequestListener {
    fun onHeaders(status: Int, contentType: String?)
    fun onData(data: ByteArray)
    fun onDone(status: Int, canceled: Boolean)
    fun onError(status: Int, message: String)
}

enum class ModelState(val code: Int) {
    LOADING(1),
    READY(2),
    UNLOADING(3),
    UNLOADED(4),
    ERROR(5);

    companion object {
        fun fromCode(code: Int): ModelState = entries.firstOrNull { it.code == code } ?: ERROR
    }
}

data class ModelStateInfo(
    val id: String,
    val state: ModelState,
    val status: Int = 0,
    val error: String? = null,
)

/** Called on arbitrary native threads on model lifecycle changes. */
fun interface ModelStateListener {
    fun onModelState(info: ModelStateInfo)
}

/**
 * Process-internal llama.cpp engine. Only one engine may exist per process; create it once
 * (for example in Application.onCreate) and close it when the process no longer needs it.
 */
class LlamaEngine private constructor(private val handle: Long) : AutoCloseable {
    private val closed = AtomicBoolean(false)
    private val stateListeners = CopyOnWriteArrayList<ModelStateListener>()

    private val _modelStates = MutableStateFlow<Map<String, ModelStateInfo>>(emptyMap())
    val modelStates: StateFlow<Map<String, ModelStateInfo>> = _modelStates.asStateFlow()

    init {
        NativeBridge.nativeSetModelStateListener(handle, NativeModelStateCallback { id, stateCode, status, error ->
            val state = ModelState.fromCode(stateCode)
            val info = ModelStateInfo(id, state, status, error)
            if (state == ModelState.UNLOADED) {
                _modelStates.update { it - id }
            } else {
                _modelStates.update { it + (id to info) }
            }
            for (listener in stateListeners) {
                listener.onModelState(info)
            }
        })
    }

    private fun checkOpen() {
        if (closed.get()) {
            throw IllegalStateException("engine is closed")
        }
    }

    fun addModelStateListener(listener: ModelStateListener) {
        stateListeners.add(listener)
    }

    fun removeModelStateListener(listener: ModelStateListener) {
        stateListeners.remove(listener)
    }

    /**
     * Load a model synchronously from a JSON config. Blocks the calling thread; call it off the
     * main thread. Throws LlamaException on failure. Config fields are documented in embed.h.
     */
    fun loadModel(configJson: String, listener: ProgressListener? = null) {
        checkOpen()
        val err = NativeBridge.nativeLoadModel(handle, configJson, listener)
        if (err != null) {
            throw LlamaException(err)
        }
    }

    /**
     * Start loading a model on a background thread. Returns immediately. onComplete is called on
     * a native thread with null on success or the exception on failure.
     */
    fun loadModelAsync(
        configJson: String,
        listener: ProgressListener? = null,
        onComplete: ((LlamaException?) -> Unit)? = null,
    ): LlamaLoad {
        checkOpen()
        val done = LoadDoneListener { status, error ->
            val ex = if (status == 0) null else LlamaException(error ?: "load failed with status $status")
            onComplete?.invoke(ex)
        }
        val id = NativeBridge.nativeLoadModelAsync(handle, configJson, listener, done)
        if (id == 0L) {
            throw LlamaException("failed to start async load")
        }
        return LlamaLoad(id)
    }

    /**
     * Suspending wrapper around loadModelAsync. Canceling the coroutine asks the native load to
     * cancel (queued loads stop before starting; an active load is discarded after it finishes).
     * Throws LlamaException on failure and CancellationException when canceled.
     */
    suspend fun loadModelAwait(configJson: String, listener: ProgressListener? = null) {
        suspendCancellableCoroutine<Unit> { cont: CancellableContinuation<Unit> ->
            val load = loadModelAsync(configJson, listener) { ex ->
                if (cont.isActive) {
                    if (ex == null) {
                        cont.resume(Unit)
                    } else {
                        cont.resumeWithException(ex)
                    }
                }
            }
            cont.invokeOnCancellation { load.cancel() }
        }
    }

    /** Returns true when the model was unloaded, false when no such id/alias is loaded. */
    fun unloadModel(modelId: String): Boolean {
        checkOpen()
        return NativeBridge.nativeUnloadModel(handle, modelId) == 0
    }

    /** Model info as JSON, or null when not loaded. Accepts an id or alias. */
    fun getModelInfo(modelId: String): String? {
        checkOpen()
        return NativeBridge.nativeGetModelInfo(handle, modelId)
    }

    /** JSON array of loaded models: [{"id":..., "state":..., "aliases":[...]}]. */
    fun listModels(): String {
        checkOpen()
        return NativeBridge.nativeListModels(handle) ?: "[]"
    }

    /**
     * JSON array of available compute devices, e.g.
     * [{"name":"CPU","description":"...","type":"cpu",...},{"name":"Vulkan0",...},{"name":"HTP0",...}].
     * Names can be passed in the model config "devices" array.
     */
    fun listDevices(): String {
        checkOpen()
        return NativeBridge.nativeListDevices(handle) ?: "[]"
    }

    /**
     * Submit an in-process request using a llama-server route path and JSON body.
     * modelId selects a model by id or alias; null is allowed when exactly one model is loaded.
     */
    fun request(
        modelId: String?,
        path: String,
        body: String,
        listener: RequestListener,
    ): LlamaRequest {
        checkOpen()
        val req = NativeBridge.nativeRequest(handle, modelId, path, body, listener)
        if (req == 0L) {
            throw LlamaException("failed to create request")
        }
        return LlamaRequest(req)
    }

    /** Low-level convenience wrapper for POST /v1/chat/completions. */
    fun chat(modelId: String?, bodyJson: String, listener: RequestListener): LlamaRequest {
        return request(modelId, "/v1/chat/completions", bodyJson, listener)
    }

    /**
     * High-level streaming chat: builds the OpenAI request body, parses SSE chunks and emits
     * text/reasoning deltas. HTTP failures and server errors terminate the flow with LlamaException.
     * Canceling the collector cancels the native request.
     */
    fun chatStream(request: ChatRequest): Flow<ChatChunk> = channelFlow {
        val parser = SseChatParser()
        val reqRef = AtomicReference<LlamaRequest?>(null)
        val finished = AtomicBoolean(false)

        fun finish(error: Throwable? = null) {
            if (finished.compareAndSet(false, true)) {
                if (error == null) close() else close(error)
            }
        }

        val listener = object : RequestListener {
            override fun onHeaders(status: Int, contentType: String?) {
                parser.onHeaders(contentType)
            }

            override fun onData(data: ByteArray) {
                try {
                    for (chunk in parser.feed(data)) {
                        trySend(chunk)
                    }
                } catch (t: Throwable) {
                    reqRef.get()?.cancel()
                    finish(t)
                }
            }

            override fun onDone(status: Int, canceled: Boolean) {
                if (status != 200) {
                    finish(LlamaException(parser.errorMessage("request failed with status $status")))
                    return
                }
                if (canceled) {
                    finish()
                    return
                }
                try {
                    val tail = if (parser.isEventStream()) parser.finishEventStream() else parser.finishNonStream()
                    for (chunk in tail) {
                        trySend(chunk)
                    }
                    finish()
                } catch (t: Throwable) {
                    finish(t)
                }
            }

            override fun onError(status: Int, message: String) {
                finish(LlamaException("$message (status $status)"))
            }
        }

        val req = request(request.model, "/v1/chat/completions", buildChatBody(request, true), listener)
        reqRef.set(req)
        awaitClose {
            if (!finished.get()) {
                req.cancel()
            }
        }
    }

    /** High-level non-streaming helper: collects chatStream() into a ChatResult. */
    suspend fun chat(request: ChatRequest): ChatResult {
        val content = StringBuilder()
        val reasoning = StringBuilder()
        var finishReason: String? = null
        chatStream(request).collect { chunk ->
            chunk.content?.let { content.append(it) }
            chunk.reasoningContent?.let { reasoning.append(it) }
            chunk.finishReason?.let { finishReason = it }
        }
        return ChatResult(content.toString(), reasoning.toString(), finishReason)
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

    /** HTTP frontend status JSON, or null when stopped. */
    fun httpInfo(): String? {
        checkOpen()
        return NativeBridge.nativeHttpGetInfo(handle)
    }

    override fun close() {
        if (closed.compareAndSet(false, true)) {
            stateListeners.clear()
            NativeBridge.nativeDestroy(handle)
        }
    }

    companion object {
        private const val HEXAGON_ASSET_DIR = "hexagon"
        private const val HEXAGON_ASSET_VERSION = "b13689"

        // Copy the HTP DSP skeletons out of the AAR assets so the prebuilt Hexagon backend can
        // open them from a real filesystem path regardless of the APK native-lib packaging mode.
        private fun prepareHexagon(context: Context) {
            if (!Build.SUPPORTED_ABIS.contains("arm64-v8a")) {
                return
            }
            val assets = context.assets
            val names = try {
                assets.list(HEXAGON_ASSET_DIR)
            } catch (_: Throwable) {
                null
            } ?: return
            if (names.isEmpty()) {
                return
            }
            val dstDir = File(context.filesDir, "hexagon")
            val marker = File(dstDir, ".version")
            if (marker.isFile && marker.readText() == HEXAGON_ASSET_VERSION &&
                names.any { it.endsWith(".so") && File(dstDir, it).isFile }
            ) {
                NativeBridge.nativeSetHexagonLibDir(dstDir.absolutePath)
                return
            }
            dstDir.mkdirs()
            for (name in names) {
                if (!name.endsWith(".so")) {
                    continue
                }
                val dst = File(dstDir, name)
                assets.open("$HEXAGON_ASSET_DIR/$name").use { input ->
                    dst.outputStream().use { output -> input.copyTo(output) }
                }
            }
            marker.writeText(HEXAGON_ASSET_VERSION)
            NativeBridge.nativeSetHexagonLibDir(dstDir.absolutePath)
        }

        /**
         * Pass a Context (for example applicationContext) so the Hexagon NPU backend can
         * extract its DSP skeleton libraries from the AAR assets before loading a model.
         * Without a Context CPU and Vulkan still work, but HTP devices cannot open a session.
         */
        fun create(
            context: Context? = null,
            verbosity: Int = 3,
            logToStderr: Boolean = false,
            requestThreads: Int = 0,
        ): LlamaEngine {
            context?.let { prepareHexagon(it) }
            val handle = NativeBridge.nativeCreate(verbosity, logToStderr, requestThreads)
            if (handle == 0L) {
                throw LlamaException("failed to create engine (only one engine per process is allowed)")
            }
            return LlamaEngine(handle)
        }
    }
}
