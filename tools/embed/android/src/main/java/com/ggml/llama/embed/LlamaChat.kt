package com.ggml.llama.embed

import org.json.JSONArray
import org.json.JSONObject

data class ChatMessage(
    val role: String,
    val content: String,
    val imageUrls: List<String> = emptyList(),
)

data class ChatRequest(
    val model: String? = null,
    val messages: List<ChatMessage>,
    val maxTokens: Int? = null,
    val temperature: Float? = null,
    val topP: Float? = null,
    val topK: Int? = null,
    val minP: Float? = null,
    val seed: Int? = null,
    val stop: List<String>? = null,
    val enableThinking: Boolean? = null,
)

data class ChatChunk(
    val content: String? = null,
    val reasoningContent: String? = null,
    val finishReason: String? = null,
)

data class ChatResult(
    val content: String,
    val reasoningContent: String,
    val finishReason: String?,
)

internal fun buildChatBody(request: ChatRequest, stream: Boolean): String {
    val root = JSONObject()
    if (!request.model.isNullOrEmpty()) {
        root.put("model", request.model)
    }
    root.put("stream", stream)
    request.maxTokens?.let { root.put("max_tokens", it) }
    request.temperature?.let { root.put("temperature", it.toDouble()) }
    request.topP?.let { root.put("top_p", it.toDouble()) }
    request.topK?.let { root.put("top_k", it) }
    request.minP?.let { root.put("min_p", it.toDouble()) }
    request.seed?.let { root.put("seed", it) }
    request.stop?.let { arr ->
        val stopArr = JSONArray()
        for (s in arr) {
            stopArr.put(s)
        }
        root.put("stop", stopArr)
    }
    request.enableThinking?.let { enabled ->
        root.put("chat_template_kwargs", JSONObject().put("enable_thinking", enabled))
    }

    val messages = JSONArray()
    for (m in request.messages) {
        val msg = JSONObject()
        msg.put("role", m.role)
        if (m.imageUrls.isEmpty()) {
            msg.put("content", m.content)
        } else {
            val parts = JSONArray()
            if (m.content.isNotEmpty()) {
                parts.put(JSONObject().put("type", "text").put("text", m.content))
            }
            for (url in m.imageUrls) {
                parts.put(
                    JSONObject()
                        .put("type", "image_url")
                        .put("image_url", JSONObject().put("url", url))
                )
            }
            msg.put("content", parts)
        }
        messages.put(msg)
    }
    root.put("messages", messages)
    return root.toString()
}

internal class SseChatParser {
    private val buffer = StringBuilder()
    private val rawBody = StringBuilder()
    private var eventStream = false

    fun onHeaders(contentType: String?) {
        eventStream = contentType?.contains("text/event-stream") == true
    }

    fun isEventStream(): Boolean = eventStream

    fun feed(data: ByteArray): List<ChatChunk> {
        val text = String(data, Charsets.UTF_8)
        if (!eventStream) {
            rawBody.append(text)
            return emptyList()
        }
        buffer.append(text)
        val out = ArrayList<ChatChunk>()
        while (true) {
            val idx = buffer.indexOf("\n\n")
            if (idx < 0) {
                break
            }
            val event = buffer.substring(0, idx)
            buffer.delete(0, idx + 2)
            processEvent(event, out)
        }
        return out
    }

    fun finishEventStream(): List<ChatChunk> {
        val out = ArrayList<ChatChunk>()
        if (buffer.isNotBlank()) {
            processEvent(buffer.toString(), out)
            buffer.setLength(0)
        }
        return out
    }

    fun finishNonStream(): List<ChatChunk> {
        val text = rawBody.toString().trim()
        if (text.isEmpty()) {
            return emptyList()
        }
        val obj = JSONObject(text)
        checkError(obj, text)
        val choices = obj.optJSONArray("choices") ?: return emptyList()
        if (choices.length() == 0) {
            return emptyList()
        }
        val choice = choices.getJSONObject(0)
        val msg = choice.optJSONObject("message")
        val content = msg?.optString("content")?.takeIf { it.isNotEmpty() }
        val reasoning = msg?.optString("reasoning_content")?.takeIf { it.isNotEmpty() }
        val finish = finishReasonOf(choice)
        if (content == null && reasoning == null && finish == null) {
            return emptyList()
        }
        return listOf(ChatChunk(content, reasoning, finish))
    }

    fun errorMessage(fallback: String): String {
        val text = rawBody.toString().trim()
        if (text.isEmpty()) {
            return fallback
        }
        return try {
            val obj = JSONObject(text)
            val err = obj.opt("error")
            when (err) {
                is JSONObject -> err.optString("message", fallback)
                is String -> err
                else -> text
            }
        } catch (_: Throwable) {
            text.ifEmpty { fallback }
        }
    }

    private fun processEvent(event: String, out: MutableList<ChatChunk>) {
        val data = StringBuilder()
        for (rawLine in event.split('\n')) {
            val line = rawLine.trimEnd('\r')
            if (!line.startsWith("data:")) {
                continue
            }
            val part = line.removePrefix("data:").trimStart()
            if (data.isNotEmpty()) {
                data.append('\n')
            }
            data.append(part)
        }
        val payload = data.toString().trim()
        if (payload.isEmpty() || payload == "[DONE]") {
            return
        }
        val obj = JSONObject(payload)
        checkError(obj, payload)
        val choices = obj.optJSONArray("choices") ?: return
        if (choices.length() == 0) {
            return
        }
        val choice = choices.getJSONObject(0)
        val finish = finishReasonOf(choice)
        var content: String? = null
        var reasoning: String? = null
        val delta = choice.optJSONObject("delta")
        if (delta != null) {
            if (!delta.isNull("content")) {
                content = delta.optString("content").takeIf { it.isNotEmpty() }
            }
            if (!delta.isNull("reasoning_content")) {
                reasoning = delta.optString("reasoning_content").takeIf { it.isNotEmpty() }
            }
        }
        if (content != null || reasoning != null || finish != null) {
            out.add(ChatChunk(content, reasoning, finish))
        }
    }

    private fun finishReasonOf(choice: JSONObject): String? {
        if (choice.isNull("finish_reason")) {
            return null
        }
        return choice.optString("finish_reason").takeIf { it.isNotEmpty() && it != "null" }
    }

    private fun checkError(obj: JSONObject, raw: String) {
        if (!obj.has("error")) {
            return
        }
        val err = obj.opt("error")
        val msg = when (err) {
            is JSONObject -> err.optString("message", raw)
            is String -> err
            else -> raw
        }
        throw LlamaException(msg)
    }
}
