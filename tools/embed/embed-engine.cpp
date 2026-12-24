// Process-internal engine: model instances, in-process requests and C ABI.

#include "embed-internal.h"

#include <algorithm>
#include <chrono>
#include <cstddef>
#include <cstring>

namespace {

static const char * model_state_name(int state) {
    switch (state) {
        case MODEL_STATE_LOADING:   return "loading";
        case MODEL_STATE_READY:     return "ready";
        case MODEL_STATE_UNLOADING: return "unloading";
        default:                    return "unknown";
    }
}

static std::mutex  g_singleton_mu;
static le_engine * g_engine = nullptr;

static server_http_context::handler_t find_handler(server_routes & routes, const std::string & path) {
    if (path == "/health" || path == "/v1/health")                     return routes.get_health;
    if (path == "/metrics")                                            return routes.get_metrics;
    if (path == "/props")                                              return routes.get_props;
    if (path == "/models" || path == "/v1/models")                     return routes.get_models;
    if (path == "/slots")                                              return routes.get_slots;
    if (path == "/lora-adapters")                                      return routes.get_lora_adapters;
    if (path == "/chat/completions" || path == "/v1/chat/completions") return routes.post_chat_completions;
    if (path == "/v1/chat/completions/control")                        return routes.post_control;
    if (path == "/v1/chat/completions/input_tokens" ||
        path == "/chat/completions/input_tokens")                      return routes.post_chat_completions_tok;
    if (path == "/v1/responses/input_tokens" ||
        path == "/responses/input_tokens")                             return routes.post_responses_tok_oai;
    if (path == "/v1/messages/count_tokens")                           return routes.post_anthropic_count_tokens;
    if (path == "/completion" || path == "/completions")               return routes.post_completions;
    if (path == "/v1/completions")                                     return routes.post_completions_oai;
    if (path == "/infill")                                             return routes.post_infill;
    if (path == "/v1/responses" || path == "/responses")               return routes.post_responses_oai;
    if (path == "/v1/messages")                                        return routes.post_anthropic_messages;
    if (path == "/v1/audio/transcriptions" ||
        path == "/audio/transcriptions")                               return routes.post_transcriptions_oai;
    if (path == "/tts")                                                return routes.post_tts;
    if (path == "/v1/audio/speech" || path == "/audio/speech")         return routes.post_speech_oai;
    if (path == "/embedding" || path == "/embeddings")                 return routes.post_embeddings;
    if (path == "/v1/embeddings")                                      return routes.post_embeddings_oai;
    if (path == "/rerank" || path == "/reranking" ||
        path == "/v1/rerank" || path == "/v1/reranking")               return routes.post_rerank;
    if (path == "/tokenize")                                           return routes.post_tokenize;
    if (path == "/detokenize")                                         return routes.post_detokenize;
    if (path == "/apply-template")                                     return routes.post_apply_template;
    if (path == "/v1/systemone")                                       return routes.post_systemone;
    return nullptr;
}

static void emit_event(
        le_request * r,
        int type,
        int status,
        int canceled,
        const char * content_type,
        const char * data,
        size_t data_len) {
    if (!r->cb) {
        return;
    }
    le_event ev;
    ev.type         = type;
    ev.status       = status;
    ev.canceled     = canceled;
    ev.content_type = content_type;
    ev.data         = data;
    ev.data_len     = data_len;
    r->cb(&ev, r->user_data);
}

static void mark_request_done(le_request * r) {
    {
        std::lock_guard<std::mutex> lock(r->done_mu);
        r->done = true;
    }
    r->done_cv.notify_all();
}

static void execute_request(ModelInstance * inst, le_request * r) {
    const std::function<bool()> should_stop = [r]() {
        return r->canceled->load(std::memory_order_relaxed);
    };

    server_http_req hreq{
        {}, // params
        {}, // headers
        r->path,
        "", // query_string
        r->body,
        {}, // files
        should_stop,
    };

    auto res = invoke_handler(*inst, hreq);
    emit_event(r, LE_EVENT_HEADERS, res->status, 0, res->content_type.c_str(), nullptr, 0);

    if (res->is_stream()) {
        std::string chunk;
        try {
            while (true) {
                chunk.clear();
                const bool has_next = res->next(chunk);
                if (!chunk.empty()) {
                    emit_event(r, LE_EVENT_DATA, res->status, 0, nullptr, chunk.data(), chunk.size());
                }
                if (!has_next) {
                    break;
                }
                if (r->canceled->load(std::memory_order_relaxed)) {
                    break;
                }
            }
        } catch (const std::exception & e) {
            emit_event(r, LE_EVENT_ERROR, 500, 0, nullptr, e.what(), std::strlen(e.what()));
        } catch (...) {
            const char * msg = "unknown error while streaming";
            emit_event(r, LE_EVENT_ERROR, 500, 0, nullptr, msg, std::strlen(msg));
        }
        res->on_complete();
        emit_event(r, LE_EVENT_DONE, res->status, r->canceled->load() ? 1 : 0, nullptr, nullptr, 0);
    } else {
        if (!res->data.empty()) {
            emit_event(r, LE_EVENT_DATA, res->status, 0, nullptr, res->data.data(), res->data.size());
        }
        res->on_complete();
        emit_event(r, LE_EVENT_DONE, res->status, r->canceled->load() ? 1 : 0, nullptr, nullptr, 0);
    }
}

static void run_request(le_request * r) {
    if (!r->setup_error.empty()) {
        emit_event(r, LE_EVENT_ERROR, r->setup_status, 0, nullptr, r->setup_error.c_str(), r->setup_error.size());
        emit_event(r, LE_EVENT_DONE, r->setup_status, 0, nullptr, nullptr, 0);
    } else {
        try {
            execute_request(r->model.get(), r);
        } catch (const std::exception & e) {
            emit_event(r, LE_EVENT_ERROR, 500, 0, nullptr, e.what(), std::strlen(e.what()));
            emit_event(r, LE_EVENT_DONE, 500, 0, nullptr, nullptr, 0);
        } catch (...) {
            const char * msg = "unknown error";
            emit_event(r, LE_EVENT_ERROR, 500, 0, nullptr, msg, std::strlen(msg));
            emit_event(r, LE_EVENT_DONE, 500, 0, nullptr, nullptr, 0);
        }
    }

    if (r->model) {
        end_request(r->model.get());
        r->model.reset();
    }

    mark_request_done(r);
}

static int model_load(
        ModelInstance & inst,
        int verbosity,
        const json & cfg,
        const std::string & id,
        le_progress_cb progress_cb,
        void * progress_ud,
        std::string & err) {
    inst.progress_cb = progress_cb;
    inst.progress_ud = progress_ud;

    const int status = parse_model_config(cfg, id, verbosity, inst.params, err);
    if (status != LE_OK) {
        return status;
    }

    inst.ctx.set_state_callback([&inst](server_state state, json payload) {
        if (state != SERVER_STATE_LOADING || !inst.progress_cb) {
            return;
        }
        std::string stage = "loading";
        double value = 0.0;
        try {
            if (payload.contains("current") && payload.at("current").is_string()) {
                stage = payload.at("current").get<std::string>();
            }
            if (payload.contains("value") && payload.at("value").is_number()) {
                value = payload.at("value").get<double>();
            }
        } catch (...) {
        }
        inst.progress_cb(stage.c_str(), (float) value, inst.progress_ud);
    });

    inst.routes = std::make_unique<server_routes>(inst.params, inst.ctx);

    if (!inst.ctx.load_model(inst.params)) {
        err = "failed to load model: " + inst.params.model.path;
        inst.state.store(MODEL_STATE_UNLOADING);
        return LE_ERROR_LOAD_FAILED;
    }

    inst.routes->update_meta(inst.ctx);

    try {
        json info = inst.routes->get_model_info();
        info["path"] = inst.params.model.path;
        if (!inst.params.mmproj.path.empty()) {
            info["mmproj"] = inst.params.mmproj.path;
        }
        info["state"] = model_state_name(MODEL_STATE_READY);
        inst.info_json = info.dump();
    } catch (...) {
        inst.info_json = "{}";
    }

    try {
        inst.loop_thread = std::thread([&inst]() {
            inst.ctx.start_loop();
        });
    } catch (const std::exception & e) {
        err = std::string("failed to start inference thread: ") + e.what();
        inst.state.store(MODEL_STATE_UNLOADING);
        return LE_ERROR_INTERNAL;
    }

    inst.state.store(MODEL_STATE_READY);

    if (progress_cb) {
        progress_cb("ready", 1.0f, progress_ud);
    }

    return LE_OK;
}

} // namespace

ModelInstance::~ModelInstance() {
    ctx.terminate();
    if (loop_thread.joinable()) {
        loop_thread.join();
    }
    routes.reset();
}

int write_buffer(const std::string & data, char * buf, size_t * buf_size) {
    if (!buf_size) {
        return LE_ERROR_INVALID_ARGUMENT;
    }
    const size_t required = data.size() + 1;
    if (!buf || *buf_size < required) {
        *buf_size = required;
        return LE_ERROR_BUFFER_TOO_SMALL;
    }
    std::memcpy(buf, data.c_str(), required);
    *buf_size = required;
    return LE_OK;
}

void set_error(char * error_buf, size_t error_buf_size, const std::string & message) {
    if (!error_buf || error_buf_size == 0) {
        return;
    }
    const size_t n = std::min(error_buf_size - 1, message.size());
    std::memcpy(error_buf, message.data(), n);
    error_buf[n] = '\0';
}

server_http_res_ptr make_error_response(const std::string & message, error_type type) {
    const json err = format_error_response(message, type);
    auto res = std::make_unique<server_http_res>();
    res->status = json_value(err, "code", 500);
    res->data = safe_json_to_str(json{{"error", err}});
    res->content_type = "application/json; charset=utf-8";
    return res;
}

server_http_res_ptr invoke_handler(ModelInstance & inst, const server_http_req & hreq) {
    const auto handler = find_handler(*inst.routes, hreq.path);
    if (!handler) {
        return make_error_response("File Not Found", ERROR_TYPE_NOT_FOUND);
    }
    try {
        auto res = handler(hreq);
        if (!res) {
            return make_error_response("handler returned no response", ERROR_TYPE_SERVER);
        }
        return res;
    } catch (const std::invalid_argument & e) {
        return make_error_response(e.what(), ERROR_TYPE_INVALID_REQUEST);
    } catch (const common_json_error & e) {
        return make_error_response(e.what(), ERROR_TYPE_INVALID_REQUEST);
    } catch (const std::exception & e) {
        return make_error_response(e.what(), ERROR_TYPE_SERVER);
    } catch (...) {
        return make_error_response("unknown error", ERROR_TYPE_SERVER);
    }
}

bool begin_request(ModelInstance * inst, const std::shared_ptr<std::atomic<bool>> & cancel) {
    std::lock_guard<std::mutex> lock(inst->mu);
    if (inst->state.load() != MODEL_STATE_READY) {
        return false;
    }
    inst->inflight++;
    inst->active_cancels.erase(
        std::remove_if(inst->active_cancels.begin(), inst->active_cancels.end(),
            [](const std::weak_ptr<std::atomic<bool>> & w) { return w.expired(); }),
        inst->active_cancels.end());
    inst->active_cancels.push_back(cancel);
    return true;
}

void end_request(ModelInstance * inst) {
    std::lock_guard<std::mutex> lock(inst->mu);
    if (inst->inflight > 0) {
        inst->inflight--;
    }
    if (inst->inflight == 0) {
        inst->cv.notify_all();
    }
}

void cancel_model_requests(ModelInstance * inst) {
    std::lock_guard<std::mutex> lock(inst->mu);
    for (auto & w : inst->active_cancels) {
        if (auto token = w.lock()) {
            token->store(true, std::memory_order_relaxed);
        }
    }
    inst->active_cancels.clear();
}

extern "C" {

le_engine * le_engine_create(const le_engine_config * config) {
    std::lock_guard<std::mutex> guard(g_singleton_mu);
    if (g_engine != nullptr) {
        return nullptr;
    }

    int verbosity = 3;
    int log_to_stderr = 1;
    if (config != nullptr) {
        const unsigned int sz = config->struct_size == 0 ? (unsigned int) sizeof(le_engine_config) : config->struct_size;
        if (sz >= offsetof(le_engine_config, verbosity) + sizeof(config->verbosity)) {
            verbosity = config->verbosity;
        }
        if (sz >= offsetof(le_engine_config, log_to_stderr) + sizeof(config->log_to_stderr)) {
            log_to_stderr = config->log_to_stderr;
        }
    }
    if (verbosity < 0 || verbosity > 5) {
        verbosity = 3;
    }

    common_init();
    common_log_set_verbosity_thold(verbosity);
    common_log_set_colors(common_log_main(), LOG_COLORS_DISABLED);
    common_log_set_stdo(common_log_main(), log_to_stderr != 0);

    llama_backend_init();
    server_stream_session_manager_start();

    le_engine * engine = new le_engine();
    engine->verbosity = verbosity;

    g_engine = engine;
    return engine;
}

void le_engine_destroy(le_engine * engine) {
    if (!engine) {
        return;
    }

    le_engine_http_stop(engine);

    for (;;) {
        std::string id;
        {
            std::lock_guard<std::mutex> lock(engine->mu);
            if (engine->models.empty()) {
                break;
            }
            id = engine->models.begin()->first;
        }
        le_engine_unload_model(engine, id.c_str());
    }

    server_stream_session_manager_stop();
    llama_backend_free();

    {
        std::lock_guard<std::mutex> guard(g_singleton_mu);
        if (g_engine == engine) {
            g_engine = nullptr;
        }
    }
    delete engine;
}

int le_engine_load_model(
        le_engine * engine,
        const char * config_json,
        le_progress_cb progress_cb,
        void * progress_user_data,
        char * error_buf,
        size_t error_buf_size) {
    if (!engine || !config_json) {
        set_error(error_buf, error_buf_size, "invalid argument");
        return LE_ERROR_INVALID_ARGUMENT;
    }

    std::lock_guard<std::mutex> load_lock(engine->load_mu);

    json cfg;
    std::string error;
    try {
        cfg = json::parse(config_json);
    } catch (const common_json_error & e) {
        set_error(error_buf, error_buf_size, std::string("invalid config JSON: ") + e.what());
        return LE_ERROR_INVALID_ARGUMENT;
    }
    if (!cfg.is_object()) {
        set_error(error_buf, error_buf_size, "config must be a JSON object");
        return LE_ERROR_INVALID_ARGUMENT;
    }

    std::string id;
    if (!cfg.contains("id") || !cfg.at("id").is_string()) {
        set_error(error_buf, error_buf_size, "missing required string field 'id'");
        return LE_ERROR_INVALID_ARGUMENT;
    }
    id = cfg.at("id").get<std::string>();
    if (id.empty()) {
        set_error(error_buf, error_buf_size, "field 'id' must not be empty");
        return LE_ERROR_INVALID_ARGUMENT;
    }

    {
        std::lock_guard<std::mutex> lock(engine->mu);
        if (engine->models.count(id) != 0) {
            set_error(error_buf, error_buf_size, "model id already loaded: " + id);
            return LE_ERROR_INVALID_ARGUMENT;
        }
    }

    auto inst = std::make_shared<ModelInstance>();
    const int status = model_load(*inst, engine->verbosity, cfg, id, progress_cb, progress_user_data, error);
    if (status != LE_OK) {
        set_error(error_buf, error_buf_size, error);
        return status;
    }

    {
        std::lock_guard<std::mutex> lock(engine->mu);
        engine->models[id] = std::move(inst);
    }

    return LE_OK;
}

int le_engine_unload_model(le_engine * engine, const char * model_id) {
    if (!engine || !model_id) {
        return LE_ERROR_INVALID_ARGUMENT;
    }

    std::lock_guard<std::mutex> load_lock(engine->load_mu);

    std::string id = model_id;
    std::shared_ptr<ModelInstance> inst;
    {
        std::lock_guard<std::mutex> lock(engine->mu);
        auto it = engine->models.find(id);
        if (it == engine->models.end()) {
            return LE_ERROR_NOT_FOUND;
        }
        inst = it->second;
        engine->models.erase(it);
    }

    {
        std::lock_guard<std::mutex> lock(inst->mu);
        inst->state.store(MODEL_STATE_UNLOADING);
    }
    cancel_model_requests(inst.get());

    inst->ctx.terminate();
    if (inst->loop_thread.joinable()) {
        inst->loop_thread.join();
    }

    {
        std::unique_lock<std::mutex> lock(inst->mu);
        inst->cv.wait(lock, [&inst]() {
            return inst->inflight == 0;
        });
    }

    inst->routes.reset();
    inst.reset();

    return LE_OK;
}

int le_engine_get_model_info(le_engine * engine, const char * model_id, char * buf, size_t * buf_size) {
    if (!engine || !model_id || !buf_size) {
        return LE_ERROR_INVALID_ARGUMENT;
    }

    std::string info;
    {
        std::lock_guard<std::mutex> lock(engine->mu);
        auto it = engine->models.find(model_id);
        if (it == engine->models.end()) {
            return LE_ERROR_NOT_FOUND;
        }
        info = it->second->info_json;
    }
    return write_buffer(info, buf, buf_size);
}

int le_engine_list_models(le_engine * engine, char * buf, size_t * buf_size) {
    if (!engine || !buf_size) {
        return LE_ERROR_INVALID_ARGUMENT;
    }

    json arr = json::array();
    {
        std::lock_guard<std::mutex> lock(engine->mu);
        for (const auto & kv : engine->models) {
            arr.push_back({
                {"id", kv.first},
                {"state", model_state_name(kv.second->state.load())},
            });
        }
    }
    return write_buffer(arr.dump(), buf, buf_size);
}

le_request * le_engine_request(
        le_engine * engine,
        const char * model_id,
        const char * path,
        const char * body,
        le_event_cb cb,
        void * user_data) {
    if (!engine || !path || !body) {
        return nullptr;
    }

    le_request * r = nullptr;
    try {
        r = new le_request();
    } catch (...) {
        return nullptr;
    }
    r->path = path;
    r->body = body;
    r->cb = cb;
    r->user_data = user_data;
    r->canceled = std::make_shared<std::atomic<bool>>(false);

    std::shared_ptr<ModelInstance> inst;
    {
        std::lock_guard<std::mutex> lock(engine->mu);
        if (model_id && model_id[0] != '\0') {
            auto it = engine->models.find(model_id);
            if (it != engine->models.end()) {
                inst = it->second;
            } else {
                r->setup_status = 404;
                r->setup_error = std::string("model not found: ") + model_id;
            }
        } else if (engine->models.size() == 1) {
            inst = engine->models.begin()->second;
        } else if (engine->models.empty()) {
            r->setup_status = 404;
            r->setup_error = "no model loaded";
        } else {
            r->setup_status = 400;
            r->setup_error = "multiple models loaded, model_id is required";
        }
    }

    if (inst) {
        if (begin_request(inst.get(), r->canceled)) {
            r->model = std::move(inst);
        } else {
            r->setup_status = 503;
            r->setup_error = "model is not ready";
        }
    }

    try {
        r->thread = std::thread([r]() {
            run_request(r);
        });
    } catch (...) {
        if (r->model) {
            end_request(r->model.get());
        }
        delete r;
        return nullptr;
    }

    return r;
}

void le_request_cancel(le_request * request) {
    if (!request || !request->canceled) {
        return;
    }
    request->canceled->store(true, std::memory_order_relaxed);
}

int le_request_wait(le_request * request, int timeout_ms) {
    if (!request) {
        return LE_ERROR_INVALID_ARGUMENT;
    }
    std::unique_lock<std::mutex> lock(request->done_mu);
    if (timeout_ms < 0) {
        request->done_cv.wait(lock, [request]() {
            return request->done;
        });
        return LE_OK;
    }
    const bool ok = request->done_cv.wait_for(lock, std::chrono::milliseconds(timeout_ms), [request]() {
        return request->done;
    });
    return ok ? LE_OK : LE_ERROR_TIMEOUT;
}

void le_request_destroy(le_request * request) {
    if (!request) {
        return;
    }
    if (request->canceled) {
        request->canceled->store(true, std::memory_order_relaxed);
    }
    if (request->thread.joinable()) {
        request->thread.join();
    }
    delete request;
}

} // extern "C"
