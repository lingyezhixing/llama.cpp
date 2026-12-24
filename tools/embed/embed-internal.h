// Shared internal declarations for the embedded engine.

#pragma once

#include "embed.h"

#include "server-context.h"
#include "server-common.h"
#include "server-queue.h"
#include "server-stream.h"

#include "arg.h"
#include "common.h"
#include "json.h"
#include "log.h"

#include <atomic>
#include <condition_variable>
#include <memory>
#include <mutex>
#include <set>
#include <string>
#include <thread>
#include <unordered_map>
#include <vector>

enum model_state_t {
    MODEL_STATE_LOADING = LE_MODEL_STATE_LOADING,
    MODEL_STATE_READY   = LE_MODEL_STATE_READY,
    MODEL_STATE_UNLOADING = LE_MODEL_STATE_UNLOADING,
};

struct ModelInstance {
    std::string id;
    common_params params;

    // destruction order matters: routes references params and ctx
    server_context ctx;
    std::unique_ptr<server_routes> routes;
    std::thread loop_thread;

    std::atomic<int> state{MODEL_STATE_LOADING};
    std::string info_json;

    std::mutex mu;
    std::condition_variable cv;
    int inflight = 0;
    std::vector<std::weak_ptr<std::atomic<bool>>> active_cancels;

    le_progress_cb progress_cb = nullptr;
    void * progress_ud = nullptr;

    ~ModelInstance();
};

struct RequestCore {
    std::string path;
    std::string body;
    std::string setup_error;
    int         setup_status = 0;

    std::shared_ptr<ModelInstance> model;

    le_event_cb cb        = nullptr;
    void *      user_data = nullptr;

    std::shared_ptr<std::atomic<bool>> canceled;

    std::mutex              done_mu;
    std::condition_variable done_cv;
    bool                    done = false;
};

struct le_request {
    std::shared_ptr<RequestCore> core;
};

struct EmbedRequestPool;

struct HttpServerState;

struct le_engine {
    std::mutex mu;
    std::unordered_map<std::string, std::shared_ptr<ModelInstance>> models;

    // serializes load / unload so two models are not loaded at the same time
    std::timed_mutex load_mu;

    int verbosity = 3;

    le_log_cb log_cb = nullptr;
    void * log_user_data = nullptr;

    std::mutex state_cb_mu;
    le_model_state_cb state_cb = nullptr;
    void * state_cb_user_data = nullptr;

    EmbedRequestPool * pool = nullptr;

    std::mutex http_mu;
    HttpServerState * http = nullptr;
};

// config parsing (embed-config.cpp)

bool cfg_get_int(const json & j, const char * key, int & out, std::string & err);
bool cfg_get_float(const json & j, const char * key, float & out, std::string & err);
bool cfg_get_bool(const json & j, const char * key, bool & out, std::string & err);
bool cfg_get_string(const json & j, const char * key, std::string & out, std::string & err);

// fills common_params for a model; on failure sets err and returns a le_status
int parse_model_config(
        const json & cfg,
        const std::string & id,
        int verbosity,
        common_params & params,
        std::string & err);

// engine helpers (embed-engine.cpp)

int write_buffer(const std::string & data, char * buf, size_t * buf_size);
void set_error(char * error_buf, size_t error_buf_size, const std::string & message);

// looks up a loaded model by id or alias; returns nullptr if not found
std::shared_ptr<ModelInstance> find_model(le_engine * engine, const std::string & name);

// returns the single loaded model, or nullptr with status/message set when ambiguous/empty
std::shared_ptr<ModelInstance> find_default_model(le_engine * engine, int & status, std::string & error);

server_http_res_ptr make_error_response(const std::string & message, error_type type);
server_http_res_ptr invoke_handler(ModelInstance & inst, const server_http_req & hreq);

bool begin_request(ModelInstance * inst, const std::shared_ptr<std::atomic<bool>> & cancel);
void end_request(ModelInstance * inst);
void cancel_model_requests(ModelInstance * inst);
