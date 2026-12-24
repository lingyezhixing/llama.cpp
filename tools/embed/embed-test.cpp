// Console test harness for the embedded engine (Windows / desktop).

#include "embed.h"
#include "base64.hpp"
#include "json.h"
#include "cpp-httplib/httplib.h"

#include <atomic>
#include <cmath>
#include <fstream>
#include <chrono>
#include <condition_variable>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <iostream>
#include <mutex>
#include <string>
#include <thread>
#include <vector>

struct test_opts {
    std::string model;
    std::string mmproj;
    std::string id = "test";
    std::string image;
    std::string prompt = "Say hello in one short sentence.";
    std::string vision_prompt = "Describe this image in one short sentence.";
    int n_ctx = 4096;
    int threads = 4;
    int gpu_layers = 0;
    bool multi = false;
    bool verbose = false;
};

static void progress_cb(const char * stage, float progress, void * ud) {
    (void) ud;
    std::printf("[progress] %-14s %5.1f%%\n", stage, progress * 100.0f);
    std::fflush(stdout);
}

struct global_test_state {
    std::atomic<int> log_count{0};
    std::mutex mu;
    std::vector<std::pair<std::string, int>> states;
};

static void test_log_cb(int level, const char * message, void * ud) {
    (void) level;
    (void) message;
    ((global_test_state *) ud)->log_count.fetch_add(1);
}

static void test_state_cb(const char * model_id, int state, int status, const char * error, void * ud) {
    (void) status;
    (void) error;
    auto * g = (global_test_state *) ud;
    std::lock_guard<std::mutex> lock(g->mu);
    g->states.emplace_back(model_id, state);
}

static bool has_state(global_test_state & g, const std::string & id, int state) {
    std::lock_guard<std::mutex> lock(g.mu);
    for (const auto & s : g.states) {
        if (s.first == id && s.second == state) {
            return true;
        }
    }
    return false;
}

struct event_ctx {
    std::mutex mu;
    std::condition_variable cv;

    int status = 0;
    bool got_headers = false;
    bool done = false;
    int done_status = 0;
    bool canceled = false;
    std::string error;
    std::string body;
    std::string raw;
    std::string sse_rest;
    std::string streamed_text;
    int chunks = 0;
    int text_chunks = 0;
    bool print_stream = true;
};

static void event_cb(const le_event * ev, void * ud) {
    auto * c = (event_ctx *) ud;
    std::lock_guard<std::mutex> lock(c->mu);

    switch (ev->type) {
        case LE_EVENT_HEADERS:
            c->status = ev->status;
            c->got_headers = true;
            break;
        case LE_EVENT_DATA: {
            c->chunks++;
            const std::string data(ev->data, ev->data_len);
            c->raw += data;
            if (c->status == 200 && c->got_headers && data.rfind("data:", 0) == 0) {
                // streaming SSE: parse content deltas for display
                c->sse_rest += data;
                for (;;) {
                    const size_t pos = c->sse_rest.find("\n\n");
                    if (pos == std::string::npos) {
                        break;
                    }
                    const std::string event = c->sse_rest.substr(0, pos);
                    c->sse_rest.erase(0, pos + 2);
                    if (event.rfind("data: ", 0) != 0) {
                        continue;
                    }
                    const std::string payload = event.substr(6);
                    if (payload == "[DONE]" || payload.empty()) {
                        continue;
                    }
                    try {
                        const common_json j = common_json::parse(payload);
                        if (j.contains("choices") && j.at("choices").is_array() && j.at("choices").size() > 0) {
                            const auto & ch = j.at("choices").at(0);
                            const auto & delta = ch.at("delta");
                            if (delta.contains("content") && delta.at("content").is_string()) {
                                const std::string piece = delta.at("content").get<std::string>();
                                if (!piece.empty()) {
                                    c->streamed_text += piece;
                                    c->text_chunks++;
                                    if (c->print_stream) {
                                        std::printf("%s", piece.c_str());
                                        std::fflush(stdout);
                                    }
                                }
                            }
                        }
                    } catch (...) {
                    }
                }
            } else {
                c->body += data;
                if (!c->streamed_text.empty()) {
                    c->streamed_text.clear();
                }
            }
            break;
        }
        case LE_EVENT_DONE:
            c->done = true;
            c->done_status = ev->status;
            c->canceled = ev->canceled != 0;
            break;
        case LE_EVENT_ERROR:
            c->error.assign(ev->data ? ev->data : "", ev->data_len);
            break;
        default:
            break;
    }
    c->cv.notify_all();
}

struct load_args {
    std::string model;
    std::string mmproj;
    std::string id;
    int n_ctx = 4096;
    int threads = 4;
    int gpu_layers = 0;
};

static std::string alias_of(const std::string & id) {
    return id + "-alias";
}

static std::string make_load_json(const load_args & a) {
    common_json cfg = common_json::object();
    cfg["id"] = a.id;
    cfg["model"] = a.model;
    cfg["aliases"] = common_json::array({common_json(alias_of(a.id))});
    if (!a.mmproj.empty()) {
        cfg["mmproj"] = a.mmproj;
        cfg["mmproj_use_gpu"] = false;
        cfg["mtmd_batch_max_tokens"] = 1024;
        cfg["video_fps"] = 4.0;
    }
    cfg["n_ctx"] = a.n_ctx;
    cfg["n_threads"] = a.threads;
    cfg["n_threads_batch"] = a.threads;
    cfg["n_gpu_layers"] = a.gpu_layers;
    cfg["n_parallel"] = 1;
    cfg["flash_attn"] = "auto";
    cfg["devices"] = common_json::array({common_json("CPU")});

    common_json sampling = common_json::object();
    sampling["temperature"] = 0.1;
    sampling["top_k"] = 20;
    sampling["top_p"] = 0.9;
    sampling["repeat_penalty"] = 1.05;
    sampling["seed"] = 42;
    cfg["default_sampling"] = sampling;
    return cfg.dump();
}

static bool load_model(le_engine * engine, const load_args & a) {
    const std::string cfg = make_load_json(a);
    char err[2048] = {0};
    const auto t0 = std::chrono::steady_clock::now();
    const int rc = le_engine_load_model(engine, cfg.c_str(), progress_cb, nullptr, err, sizeof(err));
    const double sec = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
    if (rc != LE_OK) {
        std::fprintf(stderr, "[load] FAILED rc=%d: %s\n", rc, err);
        return false;
    }
    std::printf("[load] model '%s' loaded in %.2f s\n", a.id.c_str(), sec);
    return true;
}

static std::string image_data_url(const std::string & path) {
    std::ifstream f(path, std::ios::binary);
    if (!f) {
        std::fprintf(stderr, "cannot open image: %s\n", path.c_str());
        return "";
    }
    const std::string bytes((std::istreambuf_iterator<char>(f)), std::istreambuf_iterator<char>());
    std::string mime = "image/jpeg";
    if (path.size() >= 4 && path.substr(path.size() - 4) == ".png") {
        mime = "image/png";
    }
    return "data:" + mime + ";base64," + base64::encode(bytes);
}

static std::string make_chat_body(
        const std::string & model,
        const std::string & prompt,
        bool stream,
        int max_tokens,
        const std::string & image_url = "") {
    common_json body = common_json::object();
    body["model"] = model;
    body["stream"] = stream;
    body["max_tokens"] = max_tokens;
    body["temperature"] = 0.0;
    common_json kwargs = common_json::object();
    kwargs["enable_thinking"] = false;
    body["chat_template_kwargs"] = kwargs;

    common_json msg = common_json::object();
    msg["role"] = "user";
    if (image_url.empty()) {
        msg["content"] = prompt;
    } else {
        common_json text_part = common_json::object();
        text_part["type"] = "text";
        text_part["text"] = prompt;
        common_json image_part = common_json::object();
        image_part["type"] = "image_url";
        common_json url_obj = common_json::object();
        url_obj["url"] = image_url;
        image_part["image_url"] = url_obj;
        msg["content"] = common_json::array({common_json(text_part), common_json(image_part)});
    }
    body["messages"] = common_json::array({common_json(msg)});
    return body.dump();
}

static le_request * start_chat(
        le_engine * engine,
        const std::string & model,
        const std::string & prompt,
        bool stream,
        int max_tokens,
        event_ctx & ctx,
        const std::string & image_url = "") {
    const std::string body = make_chat_body(model, prompt, stream, max_tokens, image_url);
    return le_engine_request(engine, model.c_str(), "/v1/chat/completions", body.c_str(), event_cb, &ctx);
}

static void print_response_text(const event_ctx & ctx) {
    if (!ctx.error.empty()) {
        std::fprintf(stderr, "error: %s\n", ctx.error.c_str());
        return;
    }
    if (ctx.status != 200) {
        std::fprintf(stderr, "status %d: %s\n", ctx.status, ctx.body.c_str());
        return;
    }
    try {
        const common_json j = common_json::parse(ctx.body);
        const auto & choices = j.at("choices");
        const auto & msg = choices.at(0).at("message");
        const std::string content = msg.value("content", "");
        std::printf("[chat] %s\n", content.c_str());
        const std::string finish = choices.at(0).value("finish_reason", "");
        std::printf("[chat] finish_reason=%s\n", finish.c_str());
        if (content.empty()) {
            if (msg.contains("reasoning_content") && msg.at("reasoning_content").is_string()) {
                std::printf("[chat] reasoning_content: %s\n", msg.at("reasoning_content").get<std::string>().c_str());
            }
            std::printf("[chat] raw: %s\n", ctx.body.c_str());
        }
    } catch (const std::exception & e) {
        std::fprintf(stderr, "failed to parse response: %s\nraw: %s\n", e.what(), ctx.body.c_str());
    }
}

static bool test_chat(le_engine * engine, const std::string & model, const std::string & prompt) {
    std::printf("\n=== non-streaming chat ===\n");
    event_ctx ctx;
    le_request * req = start_chat(engine, model, prompt, false, 64, ctx);
    if (!req) {
        std::fprintf(stderr, "failed to create request\n");
        return false;
    }
    le_request_wait(req, -1);
    ctx.print_stream = false;
    const bool ok = ctx.done && ctx.done_status == 200 && ctx.status == 200 && ctx.canceled == false;
    if (!ok) {
        std::fprintf(stderr, "non-stream chat failed: done=%d done_status=%d status=%d err=%s\n",
                (int) ctx.done, ctx.done_status, ctx.status, ctx.error.c_str());
        if (!ctx.body.empty()) std::fprintf(stderr, "body: %s\n", ctx.body.c_str());
    }
    print_response_text(ctx);
    le_request_destroy(req);
    return ok;
}

static bool test_stream(le_engine * engine, const std::string & model, const std::string & prompt) {
    std::printf("\n=== streaming chat ===\n");
    event_ctx ctx;
    ctx.print_stream = true;
    le_request * req = start_chat(engine, model, prompt, true, 64, ctx);
    if (!req) {
        std::fprintf(stderr, "failed to create request\n");
        return false;
    }
    le_request_wait(req, -1);
    std::printf("\n");
    const bool ok = ctx.done && ctx.done_status == 200 && ctx.status == 200 && !ctx.canceled && !ctx.streamed_text.empty();
    std::printf("[stream] text_chunks=%d chunks=%d text=\"%s\"\n", ctx.text_chunks, ctx.chunks, ctx.streamed_text.c_str());
    if (!ok) {
        std::fprintf(stderr, "stream chat failed: done=%d status=%d canceled=%d\n", (int) ctx.done, ctx.status, (int) ctx.canceled);
        std::fprintf(stderr, "raw (%zu bytes): %s\n", ctx.raw.size(), ctx.raw.substr(0, 2000).c_str());
    }
    le_request_destroy(req);
    return ok;
}

static bool test_cancel(le_engine * engine, const std::string & model) {
    std::printf("\n=== cancel streaming chat ===\n");
    event_ctx ctx;
    ctx.print_stream = false;
    const std::string prompt = "Count from 1 to 1000, one number per line.";
    le_request * req = start_chat(engine, model, prompt, true, 512, ctx);
    if (!req) {
        std::fprintf(stderr, "failed to create request\n");
        return false;
    }

    {
        std::unique_lock<std::mutex> lock(ctx.mu);
        ctx.cv.wait_for(lock, std::chrono::seconds(30), [&ctx]() {
            return ctx.text_chunks >= 2 || ctx.done || !ctx.error.empty();
        });
    }

    const bool was_running = [&]() {
        std::lock_guard<std::mutex> lock(ctx.mu);
        return !ctx.done;
    }();

    const auto t0 = std::chrono::steady_clock::now();
    le_request_cancel(req);
    const int wrc = le_request_wait(req, 5000);
    const double cancel_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
    {
        std::lock_guard<std::mutex> lock(ctx.mu);
        std::printf("[cancel] was_running=%d wait_rc=%d cancel_ms=%.0f done=%d status=%d canceled=%d text_chunks=%d\n",
                (int) was_running, wrc, cancel_ms, (int) ctx.done, ctx.done_status, (int) ctx.canceled, ctx.text_chunks);
    }
    const bool ok = wrc == LE_OK && ctx.done && ctx.canceled;
    le_request_destroy(req);
    return ok;
}

static bool test_unload_lifecycle(le_engine * engine, const std::string & model) {
    std::printf("\n=== unload while request in flight ===\n");
    event_ctx ctx;
    ctx.print_stream = false;
    const std::string prompt = "Count from 1 to 1000, one number per line.";
    le_request * req = start_chat(engine, model, prompt, true, 512, ctx);
    if (!req) {
        return false;
    }
    {
        std::unique_lock<std::mutex> lock(ctx.mu);
        ctx.cv.wait_for(lock, std::chrono::seconds(30), [&ctx]() {
            return ctx.text_chunks >= 1 || ctx.done;
        });
    }
    const auto t0 = std::chrono::steady_clock::now();
    const int rc = le_engine_unload_model(engine, model.c_str());
    le_request_wait(req, 5000);
    const double ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
    // second unload must fail with not found
    const int rc2 = le_engine_unload_model(engine, model.c_str());
    {
        std::lock_guard<std::mutex> lock(ctx.mu);
        std::printf("[unload] rc=%d rc2=%d elapsed_ms=%.0f done=%d canceled=%d\n", rc, rc2, ms, (int) ctx.done, (int) ctx.canceled);
    }
    const bool ok = rc == LE_OK && rc2 == LE_ERROR_NOT_FOUND && ctx.done;
    le_request_destroy(req);
    return ok;
}

static bool test_http(le_engine * engine, const std::string & model, const std::string & prompt) {
    std::printf("\n=== HTTP OpenAI-compatible frontend ===\n");
    char err[2048] = {0};
    const char * cfg = "{\"host\":\"127.0.0.1\",\"port\":0,\"api_key\":\"secret-key\",\"cors_origins\":\"*\"}";
    const int rc = le_engine_http_start(engine, cfg, err, sizeof(err));
    if (rc != LE_OK) {
        std::fprintf(stderr, "http start failed rc=%d: %s\n", rc, err);
        return false;
    }
    std::printf("[http] start rc=%d\n", rc);

    bool ok = true;
    int port = 0;
    {
        char buf[4096];
        size_t sz = sizeof(buf);
        if (le_engine_http_get_info(engine, buf, &sz) == LE_OK) {
            std::printf("[http] info: %s\n", buf);
            try {
                const common_json info = common_json::parse(buf);
                port = info.at("port").get<int>();
                ok &= info.at("running").get<bool>();
            } catch (...) {
                ok = false;
            }
        } else {
            ok = false;
        }
    }
    if (port <= 0) {
        le_engine_http_stop(engine);
        return false;
    }

    httplib::Client cli("127.0.0.1", port);
    cli.set_read_timeout(120, 0);

    // health is public
    {
        auto r = cli.Get("/health");
        const bool hok = r && r->status == 200;
        std::printf("[http] GET /health -> %d\n", r ? r->status : -1);
        ok &= hok;
    }

    // missing API key
    {
        const std::string body = make_chat_body(model, prompt, false, 32);
        auto r = cli.Post("/v1/chat/completions", body, "application/json");
        const bool aok = r && r->status == 401;
        std::printf("[http] POST chat without key -> %d\n", r ? r->status : -1);
        ok &= aok;
    }

    // non-streaming chat with key + browser origin
    {
        const std::string body = make_chat_body(model, prompt, false, 32);
        httplib::Headers headers = {
            {"Authorization", "Bearer secret-key"},
            {"Origin", "chrome-extension://abcdefghijklmnop"},
        };
        auto r = cli.Post("/v1/chat/completions", headers, body, "application/json");
        bool cok = r && r->status == 200;
        std::printf("[http] POST chat -> %d", r ? r->status : -1);
        if (r) {
            const std::string acao = r->get_header_value("Access-Control-Allow-Origin");
            std::printf(" ACAO=%s", acao.c_str());
            cok &= acao == "chrome-extension://abcdefghijklmnop";
        }
        std::printf("\n");
        if (r && r->body.find("\"content\"") != std::string::npos) {
            std::printf("[http] body: %s\n", r->body.substr(0, 400).c_str());
        } else if (r) {
            std::printf("[http] body: %s\n", r->body.c_str());
        }
        ok &= cok;
    }

    // streaming chat over HTTP (client collects the SSE body)
    {
        const std::string body = make_chat_body(model, prompt, true, 32);
        httplib::Headers headers = {
            {"Authorization", "Bearer secret-key"},
        };
        auto r = cli.Post("/v1/chat/completions", headers, body, "application/json");
        bool sok = r && r->status == 200 && r->body.find("data: ") != std::string::npos;
        std::printf("[http] POST chat stream -> %d, body_bytes=%zu, has_sse=%d\n",
                r ? r->status : -1, r ? r->body.size() : 0, (int) (r && r->body.find("data: ") != std::string::npos));
        if (r && !sok) {
            std::printf("[http] stream body: %s\n", r->body.substr(0, 400).c_str());
        }
        ok &= sok;
    }

    // list models
    {
        httplib::Headers headers = {
            {"Authorization", "Bearer secret-key"},
        };
        auto r = cli.Get("/v1/models", headers);
        const bool mok = r && r->status == 200 && r->body.find(model) != std::string::npos;
        std::printf("[http] GET /v1/models -> %d: %s\n", r ? r->status : -1, r ? r->body.substr(0, 300).c_str() : "");
        ok &= mok;
    }

    // browser preflight with private network request
    {
        httplib::Headers headers = {
            {"Origin", "chrome-extension://abcdefghijklmnop"},
            {"Access-Control-Request-Method", "POST"},
            {"Access-Control-Request-Headers", "authorization, content-type"},
            {"Access-Control-Request-Private-Network", "true"},
        };
        auto r = cli.Options("/v1/chat/completions", headers);
        bool pok = r && r->status == 204;
        if (r) {
            pok &= r->get_header_value("Access-Control-Allow-Private-Network") == "true";
            pok &= r->get_header_value("Access-Control-Allow-Origin") == "chrome-extension://abcdefghijklmnop";
        }
        std::printf("[http] OPTIONS preflight -> %d, allow_pna=%s\n",
                r ? r->status : -1, r ? r->get_header_value("Access-Control-Allow-Private-Network").c_str() : "");
        ok &= pok;
    }

    // stopping the HTTP frontend while a long stream is active must cancel it and return promptly
    {
        std::atomic<bool> client_done{false};
        std::thread client_thread([&]() {
            httplib::Client cli2("127.0.0.1", port);
            cli2.set_read_timeout(120, 0);
            const std::string body = make_chat_body(model, "Count from 1 to 1000, one number per line.", true, 512);
            httplib::Headers headers = {
                {"Authorization", "Bearer secret-key"},
            };
            auto r = cli2.Post("/v1/chat/completions", headers, body, "application/json");
            std::printf("[http] streaming client returned status=%d bytes=%zu\n",
                    r ? r->status : -1, r ? r->body.size() : 0);
            client_done.store(true);
        });
        std::this_thread::sleep_for(std::chrono::milliseconds(300));
        const auto t0 = std::chrono::steady_clock::now();
        le_engine_http_stop(engine);
        const double ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
        client_thread.join();
        std::printf("[http] stop during stream took %.0f ms, client_done=%d\n", ms, (int) client_done.load());
        ok &= ms < 5000.0;
    }
    {
        char buf[1024];
        size_t sz = sizeof(buf);
        if (le_engine_http_get_info(engine, buf, &sz) == LE_OK) {
            std::printf("[http] after stop: %s\n", buf);
            ok &= std::string(buf).find("\"running\":false") != std::string::npos;
        }
    }
    return ok;
}

static bool test_props_and_alias(le_engine * engine, const std::string & id, const std::string & prompt) {
    std::printf("\n=== default sampling props + alias routing ===\n");
    bool ok = true;

    {
        event_ctx ctx;
        ctx.print_stream = false;
        le_request * req = le_engine_request(engine, id.c_str(), "/props", "", event_cb, &ctx);
        le_request_wait(req, -1);
        bool pok = ctx.done && ctx.status == 200;
        try {
            const common_json j = common_json::parse(ctx.body);
            const common_json & p = j.at("default_generation_settings").at("params");
            const double temp = p.at("temperature").get<double>();
            const int top_k = p.at("top_k").get<int>();
            const long long seed = p.at("seed").get<long long>();
            const double penalty = p.at("repeat_penalty").get<double>();
            pok &= std::abs(temp - 0.1) < 1e-4 && top_k == 20 && seed == 42 && std::abs(penalty - 1.05) < 1e-4;
            std::printf("[props] temperature=%.2f top_k=%d seed=%lld repeat_penalty=%.2f\n", temp, top_k, seed, penalty);
        } catch (const std::exception & e) {
            std::fprintf(stderr, "[props] parse failed: %s body=%s\n", e.what(), ctx.body.substr(0, 400).c_str());
            pok = false;
        }
        ok &= pok;
        le_request_destroy(req);
    }

    {
        char buf[8192];
        size_t sz = sizeof(buf);
        const int rc = le_engine_get_model_info(engine, alias_of(id).c_str(), buf, &sz);
        std::printf("[alias] get_model_info('%s') rc=%d\n", alias_of(id).c_str(), rc);
        ok &= rc == LE_OK;
    }

    {
        event_ctx ctx;
        ctx.print_stream = false;
        le_request * req = start_chat(engine, alias_of(id), prompt, false, 16, ctx);
        le_request_wait(req, -1);
        print_response_text(ctx);
        ok &= ctx.done && ctx.status == 200 && !ctx.canceled;
        le_request_destroy(req);
    }

    return ok;
}

struct load_async_ctx {
    std::mutex mu;
    std::condition_variable cv;
    bool done = false;
    int status = -999;
    std::string error;
    std::atomic<int> progress{0};
};

static void load_async_progress(const char *, float, void * ud) {
    ((load_async_ctx *) ud)->progress.fetch_add(1);
}

static void load_async_done(int status, const char * error, void * ud) {
    auto * c = (load_async_ctx *) ud;
    std::lock_guard<std::mutex> lock(c->mu);
    c->status = status;
    c->error = error ? error : "";
    c->done = true;
    c->cv.notify_all();
}

static bool test_async_and_configs(le_engine * engine, const test_opts & o, global_test_state & g) {
    std::printf("\n=== async load + state/log callbacks + config validation ===\n");
    bool ok = true;

    auto expect_load_error = [&](const std::string & cfg, const std::string & needle, const char * name) {
        char err[2048] = {0};
        const int rc = le_engine_load_model(engine, cfg.c_str(), nullptr, nullptr, err, sizeof(err));
        const bool eok = rc == LE_ERROR_INVALID_ARGUMENT && std::string(err).find(needle) != std::string::npos;
        std::printf("[config] %s -> rc=%d err=\"%s\"\n", name, rc, err);
        ok &= eok;
    };

    {
        common_json cfg = common_json::object();
        cfg["id"] = "bad-lora";
        cfg["model"] = o.model;
        common_json lora = common_json::object();
        lora["path"] = "no-such-lora.gguf";
        cfg["lora"] = common_json::array({common_json(lora)});
        expect_load_error(cfg.dump(), "lora file not found", "missing lora");
    }
    {
        common_json cfg = common_json::object();
        cfg["id"] = "bad-image-tokens";
        cfg["model"] = o.model;
        cfg["image_min_tokens"] = 100;
        cfg["image_max_tokens"] = 50;
        expect_load_error(cfg.dump(), "image_min_tokens", "image token range");
    }
    {
        common_json cfg = common_json::object();
        cfg["id"] = "duplicate";
        cfg["model"] = o.model;
        cfg["aliases"] = common_json::array({common_json(alias_of(o.id))});
        expect_load_error(cfg.dump(), "already loaded", "alias collision");
    }

    // async load success
    {
        load_args a{o.model, o.mmproj, "async-model", 1024, o.threads, o.gpu_layers};
        const std::string cfg = make_load_json(a);
        load_async_ctx ctx;
        le_load_op * op = le_engine_load_model_async(engine, cfg.c_str(), load_async_progress, &ctx, load_async_done, &ctx);
        ok &= op != nullptr;
        if (op) {
            const int wrc = le_load_op_wait(op, -1);
            std::printf("[async-load] wait=%d status=%d progress=%d error=\"%s\"\n",
                    wrc, ctx.status, ctx.progress.load(), ctx.error.c_str());
            ok &= wrc == LE_OK && ctx.status == LE_OK && ctx.progress.load() > 0;
            ok &= has_state(g, "async-model", LE_MODEL_STATE_LOADING) && has_state(g, "async-model", LE_MODEL_STATE_READY);
            char buf[8192];
            size_t sz = sizeof(buf);
            ok &= le_engine_get_model_info(engine, alias_of("async-model").c_str(), buf, &sz) == LE_OK;
            le_load_op_destroy(op);

            std::printf("[async-load] unloading async-model\n");
            ok &= le_engine_unload_model(engine, "async-model") == LE_OK;
            ok &= has_state(g, "async-model", LE_MODEL_STATE_UNLOADING) && has_state(g, "async-model", LE_MODEL_STATE_UNLOADED);
        }
    }

    // async load canceled before starting or while loading
    {
        load_args a{o.model, o.mmproj, "cancel-model", 512, o.threads, o.gpu_layers};
        const std::string cfg = make_load_json(a);
        load_async_ctx ctx;
        le_load_op * op = le_engine_load_model_async(engine, cfg.c_str(), nullptr, nullptr, load_async_done, &ctx);
        ok &= op != nullptr;
        if (op) {
            le_load_op_cancel(op);
            le_load_op_wait(op, -1);
            std::printf("[async-cancel] status=%d error=\"%s\"\n", ctx.status, ctx.error.c_str());
            ok &= ctx.status == LE_ERROR_CANCELLED;
            char buf[65536];
            size_t sz = sizeof(buf);
            ok &= le_engine_list_models(engine, buf, &sz) == LE_OK;
            ok &= std::string(buf).find("\"id\":\"cancel-model\"") == std::string::npos;
            le_load_op_destroy(op);
        }
    }

    // requests queued on a 2-thread pool
    {
        const int n = 4;
        event_ctx ctxs[n];
        le_request * reqs[n] = {};
        for (int i = 0; i < n; i++) {
            reqs[i] = start_chat(engine, o.id, "Say hi.", false, 8, ctxs[i]);
        }
        for (int i = 0; i < n; i++) {
            const int wrc = le_request_wait(reqs[i], 60000);
            const bool rok = wrc == LE_OK && ctxs[i].done && ctxs[i].status == 200 && !ctxs[i].canceled;
            std::printf("[pool] req%d wait=%d done=%d status=%d\n", i, wrc, (int) ctxs[i].done, ctxs[i].status);
            ok &= rok;
            le_request_destroy(reqs[i]);
        }
    }

    return ok;
}

static void print_usage() {
    std::printf("usage: llama-embed-test --model PATH [--mmproj PATH] [--image PATH] [--id ID] [--n-ctx N] [--threads N] [--gpu-layers N] [--multi] [--prompt TEXT] [--verbose]\n");
}

int main(int argc, char ** argv) {
    test_opts o;
    for (int i = 1; i < argc; i++) {
        const std::string a = argv[i];
        auto need = [&](const char * name) -> const char * {
            if (i + 1 >= argc) {
                std::fprintf(stderr, "missing value for %s\n", name);
                std::exit(2);
            }
            return argv[++i];
        };
        if (a == "--model") o.model = need("--model");
        else if (a == "--mmproj") o.mmproj = need("--mmproj");
        else if (a == "--id") o.id = need("--id");
        else if (a == "--n-ctx") o.n_ctx = std::atoi(need("--n-ctx"));
        else if (a == "--threads") o.threads = std::atoi(need("--threads"));
        else if (a == "--gpu-layers") o.gpu_layers = std::atoi(need("--gpu-layers"));
        else if (a == "--prompt") o.prompt = need("--prompt");
        else if (a == "--image") o.image = need("--image");
        else if (a == "--multi") o.multi = true;
        else if (a == "--verbose") o.verbose = true;
        else if (a == "--help" || a == "-h") { print_usage(); return 0; }
        else { std::fprintf(stderr, "unknown arg: %s\n", a.c_str()); print_usage(); return 2; }
    }
    if (o.model.empty()) {
        print_usage();
        return 2;
    }

    global_test_state gstate;

    le_engine_config ecfg = {};
    ecfg.struct_size = sizeof(ecfg);
    ecfg.verbosity = o.verbose ? 4 : 3;
    ecfg.log_to_stderr = 0;
    ecfg.log_cb = test_log_cb;
    ecfg.log_user_data = &gstate;
    ecfg.request_threads = 2;

    le_engine * engine = le_engine_create(&ecfg);
    if (!engine) {
        std::fprintf(stderr, "le_engine_create failed\n");
        return 1;
    }
    le_engine_set_model_state_callback(engine, test_state_cb, &gstate);

    bool ok = true;

    if (!load_model(engine, {o.model, o.mmproj, o.id, o.n_ctx, o.threads, o.gpu_layers})) {
        le_engine_destroy(engine);
        return 1;
    }
    std::printf("[log] callback messages so far: %d\n", gstate.log_count.load());
    ok &= gstate.log_count.load() > 0;
    ok &= has_state(gstate, o.id, LE_MODEL_STATE_LOADING) && has_state(gstate, o.id, LE_MODEL_STATE_READY);

    // list / info
    {
        char buf[65536];
        size_t sz = sizeof(buf);
        if (le_engine_list_devices(engine, buf, &sz) == LE_OK) {
            std::printf("[devices] %s\n", buf);
        }
        sz = sizeof(buf);
        if (le_engine_list_models(engine, buf, &sz) == LE_OK) {
            std::printf("[models] %s\n", buf);
        }
        sz = sizeof(buf);
        if (le_engine_get_model_info(engine, o.id.c_str(), buf, &sz) == LE_OK) {
            std::printf("[info] %s\n", buf);
        }
    }

    if (o.multi) {
        std::printf("\n=== multi-model: load second instance ===\n");
        load_args a2{o.model, o.mmproj, o.id + "-2", 1024, o.threads, o.gpu_layers};
        if (!load_model(engine, a2)) {
            ok = false;
        } else {
            event_ctx ctx;
            le_request * req = start_chat(engine, a2.id, "What is 1+1? Answer with one digit.", false, 16, ctx);
            le_request_wait(req, -1);
            print_response_text(ctx);
            ok &= ctx.done && ctx.status == 200 && !ctx.canceled;
            le_request_destroy(req);
            std::printf("[multi] unloading second instance\n");
            ok &= le_engine_unload_model(engine, a2.id.c_str()) == LE_OK;
        }
    }

    ok &= test_props_and_alias(engine, o.id, o.prompt);
    ok &= test_async_and_configs(engine, o, gstate);
    ok &= test_chat(engine, o.id, o.prompt);
    ok &= test_stream(engine, o.id, o.prompt);
    ok &= test_cancel(engine, o.id);
    ok &= test_http(engine, o.id, o.prompt);

    if (!o.mmproj.empty()) {
        std::printf("\n=== vision chat ===\n");
        std::string image = o.image;
        if (image.empty()) {
            image = "tools/mtmd/test-1.jpeg";
        }
        const std::string url = image_data_url(image);
        if (url.empty()) {
            ok = false;
        } else {
            event_ctx ctx;
            ctx.print_stream = false;
            le_request * req = start_chat(engine, o.id, o.vision_prompt, false, 64, ctx, url);
            le_request_wait(req, -1);
            const bool vok = ctx.done && ctx.done_status == 200 && ctx.status == 200 && !ctx.canceled;
            std::printf("[vision] done=%d status=%d error=\"%s\"\n", (int) ctx.done, ctx.done_status, ctx.error.c_str());
            if (ctx.status != 200) {
                std::printf("[vision] body: %s\n", ctx.body.c_str());
            } else {
                print_response_text(ctx);
            }
            ok &= vok;
            le_request_destroy(req);
        }
    }

    // unknown model request should report an error event without crashing
    {
        event_ctx ctx;
        le_request * req = start_chat(engine, "does-not-exist", "hi", false, 8, ctx);
        le_request_wait(req, 5000);
        std::printf("\n[unknown-model] done=%d status=%d error=\"%s\"\n", (int) ctx.done, ctx.done_status, ctx.error.c_str());
        ok &= ctx.done && ctx.done_status == 404 && !ctx.error.empty();
        le_request_destroy(req);
    }

    ok &= test_unload_lifecycle(engine, o.id);
    ok &= has_state(gstate, o.id, LE_MODEL_STATE_UNLOADING) && has_state(gstate, o.id, LE_MODEL_STATE_UNLOADED);

    le_engine_destroy(engine);

    std::printf("\n=== %s ===\n", ok ? "ALL TESTS PASSED" : "SOME TESTS FAILED");
    return ok ? 0 : 1;
}
