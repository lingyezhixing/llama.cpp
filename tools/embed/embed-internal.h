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
#include <string>
#include <thread>
#include <unordered_map>
#include <vector>

enum model_state_t {
    MODEL_STATE_LOADING = 1,
    MODEL_STATE_READY,
    MODEL_STATE_UNLOADING,
};

struct ModelInstance {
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

struct le_request {
    std::string path;
    std::string body;
    std::string setup_error;
    int         setup_status = 0;

    std::shared_ptr<ModelInstance> model;

    le_event_cb cb        = nullptr;
    void *      user_data = nullptr;

    std::shared_ptr<std::atomic<bool>> canceled;

    std::thread             thread;
    std::mutex              done_mu;
    std::condition_variable done_cv;
    bool                    done = false;
};

struct HttpServerState;

struct le_engine {
    std::mutex mu;
    std::unordered_map<std::string, std::shared_ptr<ModelInstance>> models;

    // serializes load / unload so two models are not loaded at the same time
    std::mutex load_mu;

    int verbosity = 3;

    std::mutex http_mu;
    HttpServerState * http = nullptr;
};

// config parsing (embed-config.cpp)

bool cfg_get_int(const json & j, const char * key, int & out, std::string & err);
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

server_http_res_ptr make_error_response(const std::string & message, error_type type);
server_http_res_ptr invoke_handler(ModelInstance & inst, const server_http_req & hreq);

bool begin_request(ModelInstance * inst, const std::shared_ptr<std::atomic<bool>> & cancel);
void end_request(ModelInstance * inst);
void cancel_model_requests(ModelInstance * inst);
