// Model config translation: JSON -> common_params.

#include "embed-internal.h"

#include "ggml-backend.h"

#include <cctype>
#include <cstring>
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

bool cfg_get_float(const json & j, const char * key, float & out, std::string & err) {
    if (!j.contains(key)) {
        return true;
    }
    const json & v = j.at(key);
    if (!v.is_number()) {
        err = std::string("field '") + key + "' must be a number";
        return false;
    }
    out = (float) v.get<double>();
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

static bool parse_default_sampling(const json & obj, common_params_sampling & s, std::string & err) {
    if (!obj.is_object()) {
        err = "field 'default_sampling' must be an object";
        return false;
    }

    auto get_float = [&](const char * key, float & dst, uint64_t bit = 0) -> bool {
        if (!obj.contains(key)) {
            return true;
        }
        const json & v = obj.at(key);
        if (!v.is_number()) {
            err = std::string("default_sampling.") + key + " must be a number";
            return false;
        }
        dst = (float) v.get<double>();
        s.user_sampling_config |= bit;
        return true;
    };
    auto get_int = [&](const char * key, int32_t & dst, uint64_t bit = 0) -> bool {
        if (!obj.contains(key)) {
            return true;
        }
        const json & v = obj.at(key);
        if (!v.is_number_integer()) {
            err = std::string("default_sampling.") + key + " must be an integer";
            return false;
        }
        dst = v.get<int>();
        s.user_sampling_config |= bit;
        return true;
    };
    auto get_bool = [&](const char * key, bool & dst) -> bool {
        if (!obj.contains(key)) {
            return true;
        }
        const json & v = obj.at(key);
        if (!v.is_boolean()) {
            err = std::string("default_sampling.") + key + " must be a boolean";
            return false;
        }
        dst = v.get<bool>();
        return true;
    };

    using cfg_t = common_params_sampling_config;

    if (!get_float("temperature", s.temp, cfg_t::COMMON_PARAMS_SAMPLING_CONFIG_TEMP)) return false;
    if (!get_int("top_k", s.top_k, cfg_t::COMMON_PARAMS_SAMPLING_CONFIG_TOP_K)) return false;
    if (!get_float("top_p", s.top_p, cfg_t::COMMON_PARAMS_SAMPLING_CONFIG_TOP_P)) return false;
    if (!get_float("min_p", s.min_p, cfg_t::COMMON_PARAMS_SAMPLING_CONFIG_MIN_P)) return false;
    if (!get_float("top_n_sigma", s.top_n_sigma)) return false;
    if (!get_float("xtc_probability", s.xtc_probability, cfg_t::COMMON_PARAMS_SAMPLING_CONFIG_XTC_PROBABILITY)) return false;
    if (!get_float("xtc_threshold", s.xtc_threshold, cfg_t::COMMON_PARAMS_SAMPLING_CONFIG_XTC_THRESHOLD)) return false;
    if (!get_float("typical_p", s.typ_p)) return false;
    if (!get_float("dynatemp_range", s.dynatemp_range)) return false;
    if (!get_float("dynatemp_exponent", s.dynatemp_exponent)) return false;
    if (!get_int("repeat_last_n", s.penalty_last_n, cfg_t::COMMON_PARAMS_SAMPLING_CONFIG_PENALTY_LAST_N)) return false;
    if (!get_float("repeat_penalty", s.penalty_repeat, cfg_t::COMMON_PARAMS_SAMPLING_CONFIG_PENALTY_REPEAT)) return false;
    if (!get_float("frequency_penalty", s.penalty_freq)) return false;
    if (!get_float("presence_penalty", s.penalty_present)) return false;
    if (!get_float("dry_multiplier", s.dry_multiplier)) return false;
    if (!get_float("dry_base", s.dry_base)) return false;
    if (!get_int("dry_allowed_length", s.dry_allowed_length)) return false;
    if (!get_int("dry_penalty_last_n", s.dry_penalty_last_n)) return false;
    if (!get_int("mirostat", s.mirostat, cfg_t::COMMON_PARAMS_SAMPLING_CONFIG_MIROSTAT)) return false;
    if (!get_float("mirostat_tau", s.mirostat_tau, cfg_t::COMMON_PARAMS_SAMPLING_CONFIG_MIROSTAT_TAU)) return false;
    if (!get_float("mirostat_eta", s.mirostat_eta, cfg_t::COMMON_PARAMS_SAMPLING_CONFIG_MIROSTAT_ETA)) return false;
    if (!get_float("adaptive_target", s.adaptive_target)) return false;
    if (!get_float("adaptive_decay", s.adaptive_decay)) return false;
    if (!get_int("n_probs", s.n_probs)) return false;
    if (!get_int("min_keep", s.min_keep)) return false;
    if (!get_bool("ignore_eos", s.ignore_eos)) return false;
    if (obj.contains("seed")) {
        const json & v = obj.at("seed");
        if (!v.is_number_integer()) {
            err = "default_sampling.seed must be an integer";
            return false;
        }
        const long long seed = v.get<long long>();
        s.seed = seed < 0 ? LLAMA_DEFAULT_SEED : (uint32_t) seed;
    }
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

    // aliases: extra names accepted by model lookup and exposed in /models
    if (cfg.contains("aliases")) {
        const json & arr = cfg.at("aliases");
        if (!arr.is_array()) {
            err = "field 'aliases' must be an array of strings";
            return LE_ERROR_INVALID_ARGUMENT;
        }
        for (size_t i = 0; i < arr.size(); i++) {
            if (!arr.at(i).is_string()) {
                err = "field 'aliases' must contain only strings";
                return LE_ERROR_INVALID_ARGUMENT;
            }
            const std::string alias = arr.at(i).get<std::string>();
            if (alias.empty()) {
                err = "field 'aliases' must not contain empty strings";
                return LE_ERROR_INVALID_ARGUMENT;
            }
            p.model_alias.insert(alias);
        }
    }

    // default sampling parameters for requests that do not override them
    if (cfg.contains("default_sampling")) {
        if (!parse_default_sampling(cfg.at("default_sampling"), p.sampling, err)) {
            return LE_ERROR_INVALID_ARGUMENT;
        }
    }

    // multimodal options
    if (!cfg_get_bool(cfg, "mmproj_use_gpu", p.mmproj_use_gpu, err)) return LE_ERROR_INVALID_ARGUMENT;
    if (!cfg_get_int(cfg, "image_min_tokens", p.image_min_tokens, err)) return LE_ERROR_INVALID_ARGUMENT;
    if (!cfg_get_int(cfg, "image_max_tokens", p.image_max_tokens, err)) return LE_ERROR_INVALID_ARGUMENT;
    if (!cfg_get_int(cfg, "mtmd_batch_max_tokens", p.mtmd_batch_max_tokens, err)) return LE_ERROR_INVALID_ARGUMENT;
    if (!cfg_get_float(cfg, "video_fps", p.video_fps, err)) return LE_ERROR_INVALID_ARGUMENT;

    if (p.image_min_tokens > 0 && p.image_max_tokens > 0 && p.image_min_tokens > p.image_max_tokens) {
        err = "field 'image_min_tokens' must not exceed 'image_max_tokens'";
        return LE_ERROR_INVALID_ARGUMENT;
    }
    if (p.mtmd_batch_max_tokens < 1) {
        err = "field 'mtmd_batch_max_tokens' must be >= 1";
        return LE_ERROR_INVALID_ARGUMENT;
    }
    if (p.video_fps <= 0.0f) {
        err = "field 'video_fps' must be > 0";
        return LE_ERROR_INVALID_ARGUMENT;
    }

    // LoRA adapters loaded with the model
    if (cfg.contains("lora")) {
        const json & arr = cfg.at("lora");
        if (!arr.is_array()) {
            err = "field 'lora' must be an array";
            return LE_ERROR_INVALID_ARGUMENT;
        }
        for (size_t i = 0; i < arr.size(); i++) {
            const json & item = arr.at(i);
            common_adapter_lora_info info{};
            info.scale = 1.0f;
            if (item.is_string()) {
                info.path = item.get<std::string>();
            } else if (item.is_object()) {
                if (!cfg_get_string(item, "path", info.path, err)) {
                    return LE_ERROR_INVALID_ARGUMENT;
                }
                if (!cfg_get_float(item, "scale", info.scale, err)) {
                    return LE_ERROR_INVALID_ARGUMENT;
                }
            } else {
                err = "field 'lora' entries must be strings or objects";
                return LE_ERROR_INVALID_ARGUMENT;
            }
            if (info.path.empty()) {
                err = "field 'lora[].path' must not be empty";
                return LE_ERROR_INVALID_ARGUMENT;
            }
            {
                std::error_code ec;
                if (!std::filesystem::exists(std::filesystem::path(info.path), ec) || ec) {
                    err = "lora file not found: " + info.path;
                    return LE_ERROR_INVALID_ARGUMENT;
                }
            }
            p.lora_adapters.push_back(std::move(info));
        }
    }

    // compute device selection
    if (cfg.contains("devices")) {
        const json & arr = cfg.at("devices");
        if (!arr.is_array()) {
            err = "field 'devices' must be an array of strings";
            return LE_ERROR_INVALID_ARGUMENT;
        }
        std::string available;
        for (size_t i = 0; i < ggml_backend_dev_count(); i++) {
            const ggml_backend_dev_t dev = ggml_backend_dev_get(i);
            if (!available.empty()) {
                available += ", ";
            }
            available += ggml_backend_dev_name(dev);
        }
        for (size_t i = 0; i < arr.size(); i++) {
            if (!arr.at(i).is_string()) {
                err = "field 'devices' must contain only strings";
                return LE_ERROR_INVALID_ARGUMENT;
            }
            const std::string name = arr.at(i).get<std::string>();
            ggml_backend_dev_t found = nullptr;
            for (size_t d = 0; d < ggml_backend_dev_count(); d++) {
                ggml_backend_dev_t dev = ggml_backend_dev_get(d);
                auto iequals = [](const std::string & a, const char * b) {
                    if (b == nullptr) {
                        return false;
                    }
                    const size_t n = std::strlen(b);
                    if (a.size() != n) {
                        return false;
                    }
                    for (size_t k = 0; k < n; k++) {
                        if (std::tolower((unsigned char) a[k]) != std::tolower((unsigned char) b[k])) {
                            return false;
                        }
                    }
                    return true;
                };
                if (iequals(name, ggml_backend_dev_name(dev)) || iequals(name, ggml_backend_dev_description(dev))) {
                    found = dev;
                    break;
                }
            }
            if (found == nullptr) {
                err = "unknown device '" + name + "' (available: " + available + ")";
                return LE_ERROR_INVALID_ARGUMENT;
            }
            p.devices.push_back(found);
        }
        if (!p.devices.empty()) {
            // llama_model_load expects a NULL-terminated device list
            p.devices.push_back(nullptr);
        }
    }

    // the engine does not sleep on its own: the app controls unloading explicitly
    p.sleep_idle_seconds = -1;

    return LE_OK;
}
