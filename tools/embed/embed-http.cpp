// HTTP frontend for serving the OpenAI-compatible routes to other apps / browser extensions.

#include "embed-internal.h"

#include "cpp-httplib/httplib.h"

#include <algorithm>
#include <cstring>
#include <map>
#include <memory>

struct HttpKeep {
    std::function<bool()> should_stop;
    server_http_req hreq;

    HttpKeep(const httplib::Request & req, const std::string & path, std::shared_ptr<std::atomic<bool>> cancel)
        : should_stop([cancel, closed = req.is_connection_closed]() {
              return cancel->load(std::memory_order_relaxed) || closed();
          }),
          hreq(make_hreq(req, path, should_stop)) {
    }

private:
    static server_http_req make_hreq(
            const httplib::Request & req,
            const std::string & path,
            const std::function<bool()> & should_stop) {
        std::map<std::string, std::string> headers;
        for (const auto & kv : req.headers) {
            headers[kv.first] = kv.second;
        }
        std::map<std::string, std::string> params;
        for (const auto & kv : req.params) {
            params[kv.first] = kv.second;
        }
        for (const auto & kv : req.path_params) {
            params[kv.first] = kv.second;
        }
        std::string query;
        const size_t qpos = req.target.find('?');
        if (qpos != std::string::npos) {
            query = req.target.substr(qpos + 1);
        }
        return server_http_req{params, headers, path, query, req.body, {}, should_stop};
    }
};

struct HttpServerState;

struct HttpRequestGuard {
    HttpServerState * http = nullptr;
    ModelInstance * inst = nullptr;
    std::shared_ptr<std::atomic<bool>> cancel;

    ~HttpRequestGuard();
};

struct HttpServerState {
    le_engine * engine = nullptr;

    std::unique_ptr<httplib::Server> srv;
    std::thread thread;

    std::string host = "127.0.0.1";
    int port = 0;
    int actual_port = 0;
    std::string api_key;
    std::string cors_origins = "*";

    std::mutex mu;
    std::vector<std::weak_ptr<std::atomic<bool>>> active_cancels;

    bool running = false;

    void register_cancel(const std::shared_ptr<std::atomic<bool>> & cancel) {
        std::lock_guard<std::mutex> lock(mu);
        active_cancels.erase(
            std::remove_if(active_cancels.begin(), active_cancels.end(),
                [](const std::weak_ptr<std::atomic<bool>> & w) { return w.expired(); }),
            active_cancels.end());
        active_cancels.push_back(cancel);
    }

    void on_request_done(ModelInstance * inst, const std::shared_ptr<std::atomic<bool>> & cancel) {
        {
            std::lock_guard<std::mutex> lock(mu);
            active_cancels.erase(
                std::remove_if(active_cancels.begin(), active_cancels.end(),
                    [&cancel](const std::weak_ptr<std::atomic<bool>> & w) {
                        auto t = w.lock();
                        return !t || t == cancel;
                    }),
                active_cancels.end());
        }
        if (inst) {
            end_request(inst);
        }
    }

    void cancel_all() {
        std::lock_guard<std::mutex> lock(mu);
        for (auto & w : active_cancels) {
            if (auto token = w.lock()) {
                token->store(true, std::memory_order_relaxed);
            }
        }
        active_cancels.clear();
    }

    static void set_error(httplib::Response & res, const std::string & message, error_type type) {
        auto err = make_error_response(message, type);
        res.status = err->status;
        res.set_content(err->data, err->content_type.c_str());
    }

    bool select_model(const std::string & model_id, std::shared_ptr<ModelInstance> & out, httplib::Response & res) {
        std::lock_guard<std::mutex> lock(engine->mu);
        if (!model_id.empty()) {
            auto it = engine->models.find(model_id);
            if (it == engine->models.end()) {
                set_error(res, "model not found: " + model_id, ERROR_TYPE_NOT_FOUND);
                return false;
            }
            out = it->second;
            return true;
        }
        if (engine->models.size() == 1) {
            out = engine->models.begin()->second;
            return true;
        }
        if (engine->models.empty()) {
            set_error(res, "no model loaded", ERROR_TYPE_UNAVAILABLE);
            return false;
        }
        set_error(res, "multiple models loaded, specify \"model\" in the request", ERROR_TYPE_INVALID_REQUEST);
        return false;
    }

    void handle_models(httplib::Response & res) {
        std::vector<std::shared_ptr<ModelInstance>> instances;
        {
            std::lock_guard<std::mutex> lock(engine->mu);
            for (const auto & kv : engine->models) {
                instances.push_back(kv.second);
            }
        }

        const std::function<bool()> never_stop = []() { return false; };
        server_http_req hreq{{}, {}, "/v1/models", "", "", {}, never_stop};
        json data = json::array();
        for (const auto & inst : instances) {
            if (inst->state.load() != MODEL_STATE_READY) {
                continue;
            }
            auto r = invoke_handler(*inst, hreq);
            if (!r || r->is_stream() || r->status != 200) {
                continue;
            }
            try {
                json j = json::parse(r->data);
                if (j.is_object() && j.contains("data") && j.at("data").is_array()) {
                    const auto & arr = j.at("data");
                    for (size_t i = 0; i < arr.size(); i++) {
                        data.push_back(arr.at(i));
                    }
                }
            } catch (...) {
            }
        }
        json out = json::object();
        out["object"] = "list";
        out["data"] = data;
        res.status = 200;
        res.set_content(safe_json_to_str(out), "application/json; charset=utf-8");
    }

    void handle(const httplib::Request & req, httplib::Response & res, const std::string & path) {
        if (path == "/health" || path == "/v1/health") {
            res.status = 200;
            res.set_content("{\"status\":\"ok\"}", "application/json; charset=utf-8");
            return;
        }
        if (path == "/models" || path == "/v1/models") {
            handle_models(res);
            return;
        }

        std::string model_id;
        if (!req.body.empty()) {
            try {
                json body = json::parse(req.body);
                if (body.is_object() && body.contains("model") && body.at("model").is_string()) {
                    model_id = body.at("model").get<std::string>();
                }
            } catch (...) {
            }
        }

        std::shared_ptr<ModelInstance> inst;
        if (!select_model(model_id, inst, res)) {
            return;
        }

        auto cancel = std::make_shared<std::atomic<bool>>(false);
        if (!begin_request(inst.get(), cancel)) {
            set_error(res, "model is not ready", ERROR_TYPE_UNAVAILABLE);
            return;
        }
        register_cancel(cancel);

        auto guard = std::make_shared<HttpRequestGuard>();
        guard->http = this;
        guard->inst = inst.get();
        guard->cancel = cancel;

        auto keep = std::make_shared<HttpKeep>(req, path, cancel);
        auto r = invoke_handler(*inst, keep->hreq);

        res.status = r->status;
        for (const auto & kv : r->headers) {
            res.set_header(kv.first, kv.second);
        }

        if (!r->is_stream()) {
            res.set_content(r->data, r->content_type.c_str());
            r->on_complete();
            return;
        }

        std::shared_ptr<server_http_res> r_ptr(std::move(r));
        const std::string content_type = r_ptr->content_type;

        res.set_chunked_content_provider(
            content_type,
            [r_ptr, cancel, keep, guard](size_t, httplib::DataSink & sink) -> bool {
                if (cancel->load(std::memory_order_relaxed)) {
                    sink.done();
                    return true;
                }
                std::string chunk;
                bool has_next = false;
                try {
                    has_next = r_ptr->next(chunk);
                } catch (...) {
                    cancel->store(true, std::memory_order_relaxed);
                    sink.done();
                    return true;
                }
                if (!chunk.empty()) {
                    if (!sink.write(chunk.data(), chunk.size())) {
                        cancel->store(true, std::memory_order_relaxed);
                        return false;
                    }
                }
                if (!has_next) {
                    sink.done();
                }
                return true;
            },
            [r_ptr, cancel, keep, guard](bool success) mutable {
                if (!success) {
                    cancel->store(true, std::memory_order_relaxed);
                }
                r_ptr->on_complete();
                guard.reset();
                r_ptr.reset();
                keep.reset();
            });

        guard.reset();
        keep.reset();
        r_ptr.reset();
    }

    bool start(const json & cfg, std::string & err) {
        if (!cfg_get_string(cfg, "host", host, err)) return false;
        if (!cfg_get_string(cfg, "api_key", api_key, err)) return false;
        if (!cfg_get_string(cfg, "cors_origins", cors_origins, err)) return false;

        int cfg_port = 0;
        if (!cfg_get_int(cfg, "port", cfg_port, err)) return false;
        if (cfg_port < 0 || cfg_port > 65535) {
            err = "field 'port' must be in 0..65535";
            return false;
        }
        port = cfg_port;
        if (host.empty()) {
            host = "127.0.0.1";
        }

        srv = std::make_unique<httplib::Server>();
        srv->set_default_headers({{"Server", "llama-embed"}});
        srv->set_read_timeout(3600);
        srv->set_write_timeout(3600);
        srv->set_payload_max_length(64 * 1024 * 1024);

        const std::string cors = cors_origins;
        const std::string key = api_key;
        srv->set_pre_routing_handler([cors, key](const httplib::Request & req, httplib::Response & res) {
            const std::string origin = req.get_header_value("Origin");
            bool allowed = true;
            if (cors == "*") {
                res.set_header("Access-Control-Allow-Origin", origin.empty() ? "*" : origin);
                if (!origin.empty()) res.set_header("Vary", "Origin");
            } else if (cors == "localhost") {
                // same-origin only: no CORS headers
            } else if (!origin.empty()) {
                allowed = false;
                for (const auto & entry : string_split<std::string>(cors, ',')) {
                    if (string_strip(entry) == origin) {
                        res.set_header("Access-Control-Allow-Origin", origin);
                        res.set_header("Vary", "Origin");
                        allowed = true;
                        break;
                    }
                }
            }
            if (!allowed) {
                set_error(res, "origin not allowed", ERROR_TYPE_PERMISSION);
                return httplib::Server::HandlerResponse::Handled;
            }
            if (req.method == "OPTIONS") {
                res.set_header("Access-Control-Allow-Methods", "GET, POST, OPTIONS");
                res.set_header("Access-Control-Allow-Headers", "Authorization, Content-Type, X-Api-Key, X-Conversation-Id");
                if (req.has_header("Access-Control-Request-Private-Network")) {
                    res.set_header("Access-Control-Allow-Private-Network", "true");
                }
                res.status = 204;
                return httplib::Server::HandlerResponse::Handled;
            }
            if (!key.empty() && req.path != "/health" && req.path != "/v1/health") {
                std::string got = req.get_header_value("Authorization");
                if (got.empty()) {
                    got = req.get_header_value("X-Api-Key");
                }
                const std::string prefix = "Bearer ";
                if (got.rfind(prefix, 0) == 0) {
                    got = got.substr(prefix.size());
                }
                if (got != key) {
                    set_error(res, "Invalid API Key", ERROR_TYPE_AUTHENTICATION);
                    return httplib::Server::HandlerResponse::Handled;
                }
            }
            return httplib::Server::HandlerResponse::Unhandled;
        });

        struct route_spec {
            const char * method;
            const char * path;
        };
        static const route_spec route_specs[] = {
            {"GET",  "/health"},
            {"GET",  "/v1/health"},
            {"GET",  "/models"},
            {"GET",  "/v1/models"},
            {"GET",  "/props"},
            {"GET",  "/slots"},
            {"GET",  "/lora-adapters"},
            {"POST", "/chat/completions"},
            {"POST", "/v1/chat/completions"},
            {"POST", "/v1/chat/completions/control"},
            {"POST", "/chat/completions/input_tokens"},
            {"POST", "/v1/chat/completions/input_tokens"},
            {"POST", "/v1/responses/input_tokens"},
            {"POST", "/responses/input_tokens"},
            {"POST", "/v1/messages/count_tokens"},
            {"POST", "/completion"},
            {"POST", "/completions"},
            {"POST", "/v1/completions"},
            {"POST", "/infill"},
            {"POST", "/v1/responses"},
            {"POST", "/responses"},
            {"POST", "/v1/messages"},
            {"POST", "/v1/audio/transcriptions"},
            {"POST", "/audio/transcriptions"},
            {"POST", "/tts"},
            {"POST", "/v1/audio/speech"},
            {"POST", "/audio/speech"},
            {"POST", "/embedding"},
            {"POST", "/embeddings"},
            {"POST", "/v1/embeddings"},
            {"POST", "/rerank"},
            {"POST", "/reranking"},
            {"POST", "/v1/rerank"},
            {"POST", "/v1/reranking"},
            {"POST", "/tokenize"},
            {"POST", "/detokenize"},
            {"POST", "/apply-template"},
            {"POST", "/v1/systemone"},
        };

        for (const auto & spec : route_specs) {
            const std::string p = spec.path;
            auto handler = [this, p](const httplib::Request & req, httplib::Response & res) {
                this->handle(req, res, p);
            };
            if (std::strcmp(spec.method, "GET") == 0) {
                srv->Get(p, handler);
            } else {
                srv->Post(p, handler);
            }
        }

        if (port == 0) {
            actual_port = srv->bind_to_any_port(host);
            if (actual_port <= 0) {
                err = "failed to bind to " + host + " on any port";
                srv.reset();
                return false;
            }
        } else {
            if (!srv->bind_to_port(host, port)) {
                err = "failed to bind to " + host + ":" + std::to_string(port);
                srv.reset();
                return false;
            }
            actual_port = port;
        }

        running = true;
        thread = std::thread([this]() {
            srv->listen_after_bind();
            running = false;
        });
        srv->wait_until_ready();
        return true;
    }

    void stop() {
        if (!srv) {
            return;
        }
        cancel_all();
        srv->stop();
        if (thread.joinable()) {
            thread.join();
        }
        srv.reset();
        running = false;
        actual_port = 0;
    }
};

HttpRequestGuard::~HttpRequestGuard() {
    if (http) {
        http->on_request_done(inst, cancel);
    }
}
extern "C" {

int le_engine_http_start(le_engine * engine, const char * config_json, char * error_buf, size_t error_buf_size) {
    if (!engine) {
        set_error(error_buf, error_buf_size, "invalid argument");
        return LE_ERROR_INVALID_ARGUMENT;
    }

    std::lock_guard<std::mutex> http_lock(engine->http_mu);
    if (engine->http != nullptr) {
        set_error(error_buf, error_buf_size, "HTTP server is already running");
        return LE_ERROR_BUSY;
    }

    json cfg = json::object();
    if (config_json != nullptr && config_json[0] != '\0') {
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
    }

    auto state = std::make_unique<HttpServerState>();
    state->engine = engine;
    std::string err;
    if (!state->start(cfg, err)) {
        set_error(error_buf, error_buf_size, err);
        return LE_ERROR_INTERNAL;
    }
    engine->http = state.release();
    return LE_OK;
}

void le_engine_http_stop(le_engine * engine) {
    if (!engine) {
        return;
    }
    HttpServerState * state = nullptr;
    {
        std::lock_guard<std::mutex> http_lock(engine->http_mu);
        state = engine->http;
        engine->http = nullptr;
    }
    if (state) {
        state->stop();
        delete state;
    }
}

int le_engine_http_get_info(le_engine * engine, char * buf, size_t * buf_size) {
    if (!engine || !buf_size) {
        return LE_ERROR_INVALID_ARGUMENT;
    }
    std::lock_guard<std::mutex> http_lock(engine->http_mu);
    json out = json::object();
    if (engine->http == nullptr) {
        out["running"] = false;
    } else {
        auto & state = *engine->http;
        out["running"] = state.running;
        out["host"] = state.host;
        out["port"] = state.actual_port;
        out["url"] = "http://" + state.host + ":" + std::to_string(state.actual_port);
    }
    return write_buffer(out.dump(), buf, buf_size);
}

} // extern "C"
