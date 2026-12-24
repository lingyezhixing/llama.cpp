// Process-internal engine: model instances, request pool, async loading and C ABI.

#include "embed-internal.h"

#include "ggml-backend.h"

#include <algorithm>
#include <chrono>
#include <cstddef>
#include <cstring>
#include <deque>

struct le_load_op {
    le_engine * engine = nullptr;

    std::string config_json;
    le_progress_cb progress_cb = nullptr;
    void * progress_ud = nullptr;
    le_load_done_cb done_cb = nullptr;
    void * done_ud = nullptr;

    std::thread thread;

    std::mutex mu;
    std::condition_variable cv;
    bool done = false;

    std::atomic<bool> canceled{false};
};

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
        RequestCore * core,
        int type,
        int status,
        int canceled,
        const char * content_type,
        const char * data,
        size_t data_len) {
    if (!core->cb) {
        return;
    }
    le_event ev;
    ev.type         = type;
    ev.status       = status;
    ev.canceled     = canceled;
    ev.content_type = content_type;
    ev.data         = data;
    ev.data_len     = data_len;
    core->cb(&ev, core->user_data);
}

static void emit_model_state(le_engine * engine, const std::string & id, int state, int status, const std::string & error) {
    le_model_state_cb cb = nullptr;
    void * ud = nullptr;
    {
        std::lock_guard<std::mutex> lock(engine->state_cb_mu);
        cb = engine->state_cb;
        ud = engine->state_cb_user_data;
    }
    if (!cb) {
        return;
    }
    try {
        cb(id.c_str(), state, status, error.empty() ? nullptr : error.c_str(), ud);
    } catch (...) {
    }
}

static void finish_core(RequestCore * core) {
    {
        std::lock_guard<std::mutex> lock(core->done_mu);
        core->done = true;
    }
    core->done_cv.notify_all();
}

static void execute_request(RequestCore * core) {
    const std::function<bool()> should_stop = [core]() {
        return core->canceled->load(std::memory_order_relaxed);
    };

    server_http_req hreq{
        {}, // params
        {}, // headers
        core->path,
        "", // query_string
        core->body,
        {}, // files
        should_stop,
    };

    auto res = invoke_handler(*core->model, hreq);
    emit_event(core, LE_EVENT_HEADERS, res->status, 0, res->content_type.c_str(), nullptr, 0);

    if (res->is_stream()) {
        std::string chunk;
        try {
            while (true) {
                chunk.clear();
                const bool has_next = res->next(chunk);
                if (!chunk.empty()) {
                    emit_event(core, LE_EVENT_DATA, res->status, 0, nullptr, chunk.data(), chunk.size());
                }
                if (!has_next) {
                    break;
                }
                if (core->canceled->load(std::memory_order_relaxed)) {
                    break;
                }
            }
        } catch (const std::exception & e) {
            emit_event(core, LE_EVENT_ERROR, 500, 0, nullptr, e.what(), std::strlen(e.what()));
        } catch (...) {
            const char * msg = "unknown error while streaming";
            emit_event(core, LE_EVENT_ERROR, 500, 0, nullptr, msg, std::strlen(msg));
        }
        res->on_complete();
        emit_event(core, LE_EVENT_DONE, res->status, core->canceled->load() ? 1 : 0, nullptr, nullptr, 0);
    } else {
        if (!res->data.empty()) {
            emit_event(core, LE_EVENT_DATA, res->status, 0, nullptr, res->data.data(), res->data.size());
        }
        res->on_complete();
        emit_event(core, LE_EVENT_DONE, res->status, core->canceled->load() ? 1 : 0, nullptr, nullptr, 0);
    }
}

static void run_core(RequestCore * core) {
    if (!core->setup_error.empty()) {
        emit_event(core, LE_EVENT_ERROR, core->setup_status, 0, nullptr, core->setup_error.c_str(), core->setup_error.size());
        emit_event(core, LE_EVENT_DONE, core->setup_status, 0, nullptr, nullptr, 0);
    } else if (core->canceled->load(std::memory_order_relaxed)) {
        emit_event(core, LE_EVENT_DONE, 0, 1, nullptr, nullptr, 0);
    } else {
        try {
            execute_request(core);
        } catch (const std::exception & e) {
            emit_event(core, LE_EVENT_ERROR, 500, 0, nullptr, e.what(), std::strlen(e.what()));
            emit_event(core, LE_EVENT_DONE, 500, 0, nullptr, nullptr, 0);
        } catch (...) {
            const char * msg = "unknown error";
            emit_event(core, LE_EVENT_ERROR, 500, 0, nullptr, msg, std::strlen(msg));
            emit_event(core, LE_EVENT_DONE, 500, 0, nullptr, nullptr, 0);
        }
    }

    if (core->model) {
        end_request(core->model.get());
        core->model.reset();
    }

    finish_core(core);
}

static void common_log_bridge(enum ggml_log_level level, const char * text, void * user_data) {
    auto * engine = (le_engine *) user_data;
    if (engine == nullptr || engine->log_cb == nullptr) {
        return;
    }
    try {
        engine->log_cb((int) level, text != nullptr ? text : "", engine->log_user_data);
    } catch (...) {
    }
}

// model load / unload helpers

static int load_model_locked(
        le_engine * engine,
        const std::string & config_json,
        le_progress_cb progress_cb,
        void * progress_ud,
        std::string & error,
        std::string & out_id) {
    json cfg;
    try {
        cfg = json::parse(config_json.c_str());
    } catch (const common_json_error & e) {
        error = std::string("invalid config JSON: ") + e.what();
        return LE_ERROR_INVALID_ARGUMENT;
    }
    if (!cfg.is_object()) {
        error = "config must be a JSON object";
        return LE_ERROR_INVALID_ARGUMENT;
    }

    if (!cfg.contains("id") || !cfg.at("id").is_string()) {
        error = "missing required string field 'id'";
        return LE_ERROR_INVALID_ARGUMENT;
    }
    const std::string id = cfg.at("id").get<std::string>();
    if (id.empty()) {
        error = "field 'id' must not be empty";
        return LE_ERROR_INVALID_ARGUMENT;
    }

    common_params params;
    const int parse_status = parse_model_config(cfg, id, engine->verbosity, params, error);
    if (parse_status != LE_OK) {
        emit_model_state(engine, id, LE_MODEL_STATE_ERROR, parse_status, error);
        return parse_status;
    }

    // reject collisions with existing ids or aliases
    {
        std::string conflict;
        bool id_exists = false;
        {
            std::lock_guard<std::mutex> lock(engine->mu);
            id_exists = engine->models.count(id) != 0;
            for (const auto & kv : engine->models) {
                for (const auto & name : params.model_alias) {
                    if (kv.first == name || kv.second->params.model_alias.count(name) != 0) {
                        conflict = name;
                        break;
                    }
                }
                if (!conflict.empty()) {
                    break;
                }
            }
        }
        if (!conflict.empty()) {
            error = "model id or alias already loaded: " + conflict;
            if (!id_exists) {
                emit_model_state(engine, id, LE_MODEL_STATE_ERROR, LE_ERROR_INVALID_ARGUMENT, error);
            }
            return LE_ERROR_INVALID_ARGUMENT;
        }
    }

    emit_model_state(engine, id, LE_MODEL_STATE_LOADING, 0, "");

    auto instance = std::make_shared<ModelInstance>();
    instance->id = id;
    instance->params = std::move(params);
    instance->progress_cb = progress_cb;
    instance->progress_ud = progress_ud;

    instance->ctx.set_state_callback([instance](server_state state, json payload) {
        if (state != SERVER_STATE_LOADING || !instance->progress_cb) {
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
        instance->progress_cb(stage.c_str(), (float) value, instance->progress_ud);
    });

    instance->routes = std::make_unique<server_routes>(instance->params, instance->ctx);

    if (!instance->ctx.load_model(instance->params)) {
        error = "failed to load model: " + instance->params.model.path;
        instance->state.store(MODEL_STATE_UNLOADING);
        instance->routes.reset();
        emit_model_state(engine, id, LE_MODEL_STATE_ERROR, LE_ERROR_LOAD_FAILED, error);
        return LE_ERROR_LOAD_FAILED;
    }

    instance->routes->update_meta(instance->ctx);

    try {
        json info = instance->routes->get_model_info();
        info["id"] = instance->id;
        info["path"] = instance->params.model.path;
        if (!instance->params.mmproj.path.empty()) {
            info["mmproj"] = instance->params.mmproj.path;
        }
        info["state"] = "ready";
        json aliases_json = json::array();
        for (const auto & alias : instance->params.model_alias) {
            aliases_json.push_back(alias);
        }
        info["aliases"] = aliases_json;
        instance->info_json = info.dump();
    } catch (...) {
        instance->info_json = "{}";
    }

    try {
        instance->loop_thread = std::thread([instance]() {
            instance->ctx.start_loop();
        });
    } catch (const std::exception & e) {
        error = std::string("failed to start inference thread: ") + e.what();
        instance->state.store(MODEL_STATE_UNLOADING);
        emit_model_state(engine, id, LE_MODEL_STATE_ERROR, LE_ERROR_INTERNAL, error);
        return LE_ERROR_INTERNAL;
    }

    instance->state.store(MODEL_STATE_READY);

    {
        std::lock_guard<std::mutex> lock(engine->mu);
        engine->models[id] = instance;
    }

    out_id = id;
    emit_model_state(engine, id, LE_MODEL_STATE_READY, 0, "");

    if (progress_cb) {
        progress_cb("ready", 1.0f, progress_ud);
    }
    return LE_OK;
}

static int unload_model_locked(le_engine * engine, const std::string & id) {
    std::shared_ptr<ModelInstance> instance;
    {
        std::lock_guard<std::mutex> lock(engine->mu);
        auto it = engine->models.find(id);
        if (it == engine->models.end()) {
            return LE_ERROR_NOT_FOUND;
        }
        instance = it->second;
        engine->models.erase(it);
    }

    emit_model_state(engine, id, LE_MODEL_STATE_UNLOADING, 0, "");

    {
        std::lock_guard<std::mutex> lock(instance->mu);
        instance->state.store(MODEL_STATE_UNLOADING);
    }
    cancel_model_requests(instance.get());

    instance->ctx.terminate();
    if (instance->loop_thread.joinable()) {
        instance->loop_thread.join();
    }

    {
        std::unique_lock<std::mutex> lock(instance->mu);
        instance->cv.wait(lock, [&instance]() {
            return instance->inflight == 0;
        });
    }

    instance->routes.reset();
    instance.reset();

    emit_model_state(engine, id, LE_MODEL_STATE_UNLOADED, 0, "");
    return LE_OK;
}

static void load_op_thread(le_load_op * op) {
    int status = LE_OK;
    std::string error;

    std::unique_lock<std::timed_mutex> lk(op->engine->load_mu, std::defer_lock);
    bool locked = false;
    while (!op->canceled.load(std::memory_order_relaxed)) {
        if (lk.try_lock_for(std::chrono::milliseconds(50))) {
            locked = true;
            break;
        }
    }

    if (!locked) {
        status = LE_ERROR_CANCELLED;
        error = "load canceled";
    } else {
        std::string loaded_id;
        status = load_model_locked(op->engine, op->config_json, op->progress_cb, op->progress_ud, error, loaded_id);
        if (status == LE_OK && op->canceled.load(std::memory_order_relaxed)) {
            unload_model_locked(op->engine, loaded_id);
            status = LE_ERROR_CANCELLED;
            error = "load canceled";
        }
    }

    if (op->done_cb) {
        try {
            op->done_cb(status, status == LE_OK ? nullptr : error.c_str(), op->done_ud);
        } catch (...) {
        }
    }
    {
        std::lock_guard<std::mutex> lock(op->mu);
        op->done = true;
    }
    op->cv.notify_all();
}

} // namespace

// worker pool for in-process requests

struct EmbedRequestPool {
    std::mutex mu;
    std::condition_variable cv;
    std::deque<std::shared_ptr<RequestCore>> queue;
    std::vector<std::thread> workers;
    bool stopping = false;

    void start(int num_threads) {
        std::lock_guard<std::mutex> lock(mu);
        for (int i = 0; i < num_threads; i++) {
            workers.emplace_back([this]() {
                worker_loop();
            });
        }
    }

    void submit(const std::shared_ptr<RequestCore> & core) {
        {
            std::lock_guard<std::mutex> lock(mu);
            queue.push_back(core);
        }
        cv.notify_one();
    }

    void worker_loop() {
        for (;;) {
            std::shared_ptr<RequestCore> task;
            {
                std::unique_lock<std::mutex> lock(mu);
                cv.wait(lock, [this]() {
                    return stopping || !queue.empty();
                });
                if (queue.empty()) {
                    if (stopping) {
                        return;
                    }
                    continue;
                }
                task = queue.front();
                queue.pop_front();
            }
            run_core(task.get());
        }
    }

    void stop() {
        {
            std::lock_guard<std::mutex> lock(mu);
            stopping = true;
        }
        cv.notify_all();
        for (auto & t : workers) {
            if (t.joinable()) {
                t.join();
            }
        }
        workers.clear();
    }
};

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

std::shared_ptr<ModelInstance> find_model(le_engine * engine, const std::string & name) {
    std::lock_guard<std::mutex> lock(engine->mu);
    auto it = engine->models.find(name);
    if (it != engine->models.end()) {
        return it->second;
    }
    for (const auto & kv : engine->models) {
        if (kv.second->params.model_alias.count(name) != 0) {
            return kv.second;
        }
    }
    return nullptr;
}

std::shared_ptr<ModelInstance> find_default_model(le_engine * engine, int & status, std::string & error) {
    std::lock_guard<std::mutex> lock(engine->mu);
    if (engine->models.size() == 1) {
        return engine->models.begin()->second;
    }
    if (engine->models.empty()) {
        status = 404;
        error = "no model loaded";
        return nullptr;
    }
    status = 400;
    error = "multiple models loaded, model_id is required";
    return nullptr;
}

server_http_res_ptr make_error_response(const std::string & message, error_type type) {
    const json err = format_error_response(message, type);
    auto res = std::make_unique<server_http_res>();
    res->status = err.value("code", 500);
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
    le_log_cb log_cb = nullptr;
    void * log_ud = nullptr;
    int request_threads = 4;
    if (config != nullptr) {
        const unsigned int sz = config->struct_size == 0 ? (unsigned int) sizeof(le_engine_config) : config->struct_size;
        if (sz >= offsetof(le_engine_config, verbosity) + sizeof(config->verbosity)) {
            verbosity = config->verbosity;
        }
        if (sz >= offsetof(le_engine_config, log_to_stderr) + sizeof(config->log_to_stderr)) {
            log_to_stderr = config->log_to_stderr;
        }
        if (sz >= offsetof(le_engine_config, log_cb) + sizeof(config->log_cb)) {
            log_cb = config->log_cb;
        }
        if (sz >= offsetof(le_engine_config, log_user_data) + sizeof(config->log_user_data)) {
            log_ud = config->log_user_data;
        }
        if (sz >= offsetof(le_engine_config, request_threads) + sizeof(config->request_threads)) {
            request_threads = config->request_threads;
        }
    }
    if (verbosity < 0 || verbosity > 5) {
        verbosity = 3;
    }
    if (request_threads <= 0) {
        request_threads = 4;
    }
    request_threads = std::min(request_threads, 32);

    common_init();
    common_log_set_verbosity_thold(verbosity);
    common_log_set_colors(common_log_main(), LOG_COLORS_DISABLED);
    common_log_set_stdo(common_log_main(), log_to_stderr != 0);

    le_engine * engine = new le_engine();
    engine->verbosity = verbosity;
    engine->log_cb = log_cb;
    engine->log_user_data = log_ud;
    if (log_cb != nullptr) {
        common_log_set_callback(common_log_main(), common_log_bridge, engine);
    }

    engine->pool = new EmbedRequestPool();
    engine->pool->start(request_threads);

    llama_backend_init();
    server_stream_session_manager_start();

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

    if (engine->pool != nullptr) {
        engine->pool->stop();
        delete engine->pool;
        engine->pool = nullptr;
    }

    {
        std::lock_guard<std::mutex> lock(engine->state_cb_mu);
        engine->state_cb = nullptr;
        engine->state_cb_user_data = nullptr;
    }

    server_stream_session_manager_stop();
    llama_backend_free();

    if (engine->log_cb != nullptr) {
        common_log_set_callback(common_log_main(), nullptr, nullptr);
        engine->log_cb = nullptr;
    }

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

    std::lock_guard<std::timed_mutex> load_lock(engine->load_mu);
    std::string error;
    std::string loaded_id;
    const int status = load_model_locked(engine, config_json, progress_cb, progress_user_data, error, loaded_id);
    if (status != LE_OK) {
        set_error(error_buf, error_buf_size, error);
    }
    return status;
}

le_load_op * le_engine_load_model_async(
        le_engine * engine,
        const char * config_json,
        le_progress_cb progress_cb,
        void * progress_user_data,
        le_load_done_cb done_cb,
        void * done_user_data) {
    if (!engine || !config_json) {
        return nullptr;
    }
    le_load_op * op = nullptr;
    try {
        op = new le_load_op();
    } catch (...) {
        return nullptr;
    }
    op->engine = engine;
    op->config_json = config_json;
    op->progress_cb = progress_cb;
    op->progress_ud = progress_user_data;
    op->done_cb = done_cb;
    op->done_ud = done_user_data;
    try {
        op->thread = std::thread([op]() {
            load_op_thread(op);
        });
    } catch (...) {
        delete op;
        return nullptr;
    }
    return op;
}

void le_load_op_cancel(le_load_op * op) {
    if (!op) {
        return;
    }
    op->canceled.store(true, std::memory_order_relaxed);
}

int le_load_op_wait(le_load_op * op, int timeout_ms) {
    if (!op) {
        return LE_ERROR_INVALID_ARGUMENT;
    }
    std::unique_lock<std::mutex> lock(op->mu);
    if (timeout_ms < 0) {
        op->cv.wait(lock, [op]() { return op->done; });
        return LE_OK;
    }
    const bool ok = op->cv.wait_for(lock, std::chrono::milliseconds(timeout_ms), [op]() { return op->done; });
    return ok ? LE_OK : LE_ERROR_TIMEOUT;
}

void le_load_op_destroy(le_load_op * op) {
    if (!op) {
        return;
    }
    op->canceled.store(true, std::memory_order_relaxed);
    if (op->thread.joinable()) {
        op->thread.join();
    }
    delete op;
}

int le_engine_set_model_state_callback(le_engine * engine, le_model_state_cb cb, void * user_data) {
    if (!engine) {
        return LE_ERROR_INVALID_ARGUMENT;
    }
    std::lock_guard<std::mutex> lock(engine->state_cb_mu);
    engine->state_cb = cb;
    engine->state_cb_user_data = user_data;
    return LE_OK;
}

int le_engine_unload_model(le_engine * engine, const char * model_id) {
    if (!engine || !model_id) {
        return LE_ERROR_INVALID_ARGUMENT;
    }
    std::lock_guard<std::timed_mutex> load_lock(engine->load_mu);
    return unload_model_locked(engine, model_id);
}

int le_engine_get_model_info(le_engine * engine, const char * model_id, char * buf, size_t * buf_size) {
    if (!engine || !model_id || !buf_size) {
        return LE_ERROR_INVALID_ARGUMENT;
    }

    auto instance = find_model(engine, model_id);
    if (!instance) {
        return LE_ERROR_NOT_FOUND;
    }
    return write_buffer(instance->info_json, buf, buf_size);
}

int le_engine_list_models(le_engine * engine, char * buf, size_t * buf_size) {
    if (!engine || !buf_size) {
        return LE_ERROR_INVALID_ARGUMENT;
    }

    json arr = json::array();
    {
        std::lock_guard<std::mutex> lock(engine->mu);
        for (const auto & kv : engine->models) {
            json aliases = json::array();
            for (const auto & alias : kv.second->params.model_alias) {
                if (alias != kv.first) {
                    aliases.push_back(alias);
                }
            }
            arr.push_back({
                {"id", kv.first},
                {"state", model_state_name(kv.second->state.load())},
                {"aliases", aliases},
            });
        }
    }
    return write_buffer(arr.dump(), buf, buf_size);
}

int le_engine_list_devices(le_engine * engine, char * buf, size_t * buf_size) {
    if (!engine || !buf_size) {
        return LE_ERROR_INVALID_ARGUMENT;
    }

    json arr = json::array();
    const size_t n_devices = ggml_backend_dev_count();
    for (size_t i = 0; i < n_devices; i++) {
        ggml_backend_dev_t dev = ggml_backend_dev_get(i);
        const char * type = "unknown";
        switch (ggml_backend_dev_type(dev)) {
            case GGML_BACKEND_DEVICE_TYPE_CPU:   type = "cpu";   break;
            case GGML_BACKEND_DEVICE_TYPE_GPU:   type = "gpu";   break;
            case GGML_BACKEND_DEVICE_TYPE_IGPU:  type = "igpu";  break;
            case GGML_BACKEND_DEVICE_TYPE_ACCEL: type = "accel"; break;
            case GGML_BACKEND_DEVICE_TYPE_META:  type = "meta";  break;
            default: break;
        }
        size_t free_mem = 0;
        size_t total_mem = 0;
        ggml_backend_dev_memory(dev, &free_mem, &total_mem);
        arr.push_back({
            {"name",        ggml_backend_dev_name(dev)},
            {"description", ggml_backend_dev_description(dev)},
            {"type",        type},
            {"memory_free",  (unsigned long long) free_mem},
            {"memory_total", (unsigned long long) total_mem},
        });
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

    std::shared_ptr<RequestCore> core;
    try {
        core = std::make_shared<RequestCore>();
    } catch (...) {
        return nullptr;
    }
    core->path = path;
    core->body = body;
    core->cb = cb;
    core->user_data = user_data;
    core->canceled = std::make_shared<std::atomic<bool>>(false);

    std::shared_ptr<ModelInstance> instance;
    if (model_id && model_id[0] != '\0') {
        instance = find_model(engine, model_id);
        if (!instance) {
            core->setup_status = 404;
            core->setup_error = std::string("model not found: ") + model_id;
        }
    } else {
        int status = 0;
        std::string error;
        instance = find_default_model(engine, status, error);
        if (!instance) {
            core->setup_status = status;
            core->setup_error = error;
        }
    }

    if (instance) {
        if (begin_request(instance.get(), core->canceled)) {
            core->model = std::move(instance);
        } else {
            core->setup_status = 503;
            core->setup_error = "model is not ready";
        }
    }

    le_request * handle = nullptr;
    try {
        handle = new le_request();
    } catch (...) {
        if (core->model) {
            end_request(core->model.get());
        }
        return nullptr;
    }
    handle->core = core;

    if (engine->pool == nullptr) {
        // engine is shutting down
        core->canceled->store(true, std::memory_order_relaxed);
        if (core->model) {
            end_request(core->model.get());
        }
        delete handle;
        return nullptr;
    }
    engine->pool->submit(core);
    return handle;
}

void le_request_cancel(le_request * request) {
    if (!request || !request->core || !request->core->canceled) {
        return;
    }
    request->core->canceled->store(true, std::memory_order_relaxed);
}

int le_request_wait(le_request * request, int timeout_ms) {
    if (!request || !request->core) {
        return LE_ERROR_INVALID_ARGUMENT;
    }
    RequestCore * core = request->core.get();
    std::unique_lock<std::mutex> lock(core->done_mu);
    if (timeout_ms < 0) {
        core->done_cv.wait(lock, [core]() {
            return core->done;
        });
        return LE_OK;
    }
    const bool ok = core->done_cv.wait_for(lock, std::chrono::milliseconds(timeout_ms), [core]() {
        return core->done;
    });
    return ok ? LE_OK : LE_ERROR_TIMEOUT;
}

void le_request_destroy(le_request * request) {
    if (!request) {
        return;
    }
    le_request_cancel(request);
    if (request->core) {
        le_request_wait(request, -1);
    }
    delete request;
}

} // extern "C"
