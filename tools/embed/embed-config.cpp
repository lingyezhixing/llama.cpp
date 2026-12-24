// Model config translation: JSON -> common_params.

#include "embed-internal.h"

#include <filesystem>

bool cfg_get_int(const json & j, const char * key, int & out, std::string & err) {
    if (!j.contains(key)) {
        return true;
    }
    const json & v = j.at(key);
    if (!v.is_number_integer()) {
        err = std::string("field '") + key + "' must be an integer";
        return false;
    }
    out = v.get<int>();
    return true;
}

bool cfg_get_bool(const json & j, const char * key, bool & out, std::string & err) {
    if (!j.contains(key)) {
        return true;
    }
    const json & v = j.at(key);
    if (!v.is_boolean()) {
        err = std::string("field '") + key + "' must be a boolean";
        return false;
    }
    out = v.get<bool>();
    return true;
}

bool cfg_get_string(const json & j, const char * key, std::string & out, std::string & err) {
    if (!j.contains(key)) {
        return true;
    }
    const json & v = j.at(key);
    if (!v.is_string()) {
        err = std::string("field '") + key + "' must be a string";
        return false;
    }
    out = v.get<std::string>();
    return true;
}

static bool parse_flash_attn(const std::string & value, enum llama_flash_attn_type & out, std::string & err) {
    if (value.empty() || value == "auto") {
        out = LLAMA_FLASH_ATTN_TYPE_AUTO;
        return true;
    }
    if (value == "on" || value == "true" || value == "1") {
        out = LLAMA_FLASH_ATTN_TYPE_ENABLED;
        return true;
    }
    if (value == "off" || value == "false" || value == "0") {
        out = LLAMA_FLASH_ATTN_TYPE_DISABLED;
        return true;
    }
    err = "field 'flash_attn' must be 'auto', 'on' or 'off'";
    return false;
}

static bool parse_cache_type(const json & j, const char * key, ggml_type & out, std::string & err) {
    std::string value;
    if (!cfg_get_string(j, key, value, err)) {
        return false;
    }
    if (value.empty()) {
        return true;
    }
    const ggml_type type = common_parse_kv_cache_type(value);
    if (type == GGML_TYPE_COUNT) {
        err = std::string("unsupported cache type for '") + key + "': " + value;
        return false;
    }
    out = type;
    return true;
}

int parse_model_config(
        const json & cfg,
        const std::string & id,
        int verbosity,
        common_params & p,
        std::string & err) {
    std::string model_path;
    if (!cfg_get_string(cfg, "model", model_path, err)) {
        return LE_ERROR_INVALID_ARGUMENT;
    }
    if (model_path.empty() && cfg.contains("model_path")) {
        if (!cfg_get_string(cfg, "model_path", model_path, err)) {
            return LE_ERROR_INVALID_ARGUMENT;
        }
    }
    if (model_path.empty()) {
        err = "missing required field 'model'";
        return LE_ERROR_INVALID_ARGUMENT;
    }
    {
        std::error_code ec;
        if (!std::filesystem::exists(std::filesystem::path(model_path), ec) || ec) {
            err = "model file not found: " + model_path;
            return LE_ERROR_INVALID_ARGUMENT;
        }
    }

    std::string mmproj_path;
    if (!cfg_get_string(cfg, "mmproj", mmproj_path, err)) {
        return LE_ERROR_INVALID_ARGUMENT;
    }
    if (!mmproj_path.empty()) {
        std::error_code ec;
        if (!std::filesystem::exists(std::filesystem::path(mmproj_path), ec) || ec) {
            err = "mmproj file not found: " + mmproj_path;
            return LE_ERROR_INVALID_ARGUMENT;
        }
    }

    p = common_params();

    p.model.path = model_path;
    p.mmproj.path = mmproj_path;
    p.model_alias.insert(id);
    p.verbosity = verbosity;

    int threads = common_cpu_get_num_math();
    if (threads <= 0) {
        threads = (int) std::thread::hardware_concurrency();
    }
    if (threads <= 0) {
        threads = 1;
    }
    int threads_batch = threads;

    // explicit defaults for the fields whose common_params defaults are tuned for the CLI
    p.n_gpu_layers = 0;
    p.fit_params = false;

    if (!cfg_get_int(cfg, "n_ctx", p.n_ctx, err)) return LE_ERROR_INVALID_ARGUMENT;
    if (!cfg_get_int(cfg, "n_batch", p.n_batch, err)) return LE_ERROR_INVALID_ARGUMENT;
    if (!cfg_get_int(cfg, "n_ubatch", p.n_ubatch, err)) return LE_ERROR_INVALID_ARGUMENT;
    if (!cfg_get_int(cfg, "n_threads", threads, err)) return LE_ERROR_INVALID_ARGUMENT;
    if (!cfg_get_int(cfg, "n_threads_batch", threads_batch, err)) return LE_ERROR_INVALID_ARGUMENT;
    if (!cfg_get_int(cfg, "n_gpu_layers", p.n_gpu_layers, err)) return LE_ERROR_INVALID_ARGUMENT;
    if (!cfg_get_int(cfg, "n_parallel", p.n_parallel, err)) return LE_ERROR_INVALID_ARGUMENT;
    if (!cfg_get_bool(cfg, "kv_unified", p.kv_unified, err)) return LE_ERROR_INVALID_ARGUMENT;
    if (!cfg_get_bool(cfg, "embedding", p.embedding, err)) return LE_ERROR_INVALID_ARGUMENT;
    if (!cfg_get_bool(cfg, "use_jinja", p.use_jinja, err)) return LE_ERROR_INVALID_ARGUMENT;
    if (!cfg_get_bool(cfg, "fit", p.fit_params, err)) return LE_ERROR_INVALID_ARGUMENT;
    if (!cfg_get_bool(cfg, "warmup", p.warmup, err)) return LE_ERROR_INVALID_ARGUMENT;
    if (!cfg_get_string(cfg, "chat_template", p.chat_template, err)) return LE_ERROR_INVALID_ARGUMENT;

    if (p.n_ctx < 0) {
        err = "field 'n_ctx' must be >= 0";
        return LE_ERROR_INVALID_ARGUMENT;
    }
    if (p.n_batch < 32 || p.n_ubatch < 32) {
        err = "fields 'n_batch' and 'n_ubatch' must be >= 32";
        return LE_ERROR_INVALID_ARGUMENT;
    }
    if (p.n_parallel < 1) {
        err = "field 'n_parallel' must be >= 1";
        return LE_ERROR_INVALID_ARGUMENT;
    }
    if (threads < 1) {
        err = "field 'n_threads' must be >= 1";
        return LE_ERROR_INVALID_ARGUMENT;
    }
    if (threads_batch < 1) {
        err = "field 'n_threads_batch' must be >= 1";
        return LE_ERROR_INVALID_ARGUMENT;
    }

    p.cpuparams.n_threads = threads;
    p.cpuparams_batch.n_threads = threads_batch;

    std::string flash_attn = "auto";
    if (!cfg_get_string(cfg, "flash_attn", flash_attn, err)) return LE_ERROR_INVALID_ARGUMENT;
    if (!parse_flash_attn(flash_attn, p.flash_attn_type, err)) return LE_ERROR_INVALID_ARGUMENT;

    if (!parse_cache_type(cfg, "cache_type_k", p.cache_type_k, err)) return LE_ERROR_INVALID_ARGUMENT;
    if (!parse_cache_type(cfg, "cache_type_v", p.cache_type_v, err)) return LE_ERROR_INVALID_ARGUMENT;

    // the engine does not sleep on its own: the app controls unloading explicitly
    p.sleep_idle_seconds = -1;

    return LE_OK;
}
