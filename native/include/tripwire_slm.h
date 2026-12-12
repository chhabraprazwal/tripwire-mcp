#ifndef TRIPWIRE_SLM_H
#define TRIPWIRE_SLM_H

#include <stddef.h>
#include <stdint.h>

#ifdef _WIN32
#  ifdef TRIPWIRE_BUILDING_DLL
#    define TRIPWIRE_API __declspec(dllexport)
#  else
#    define TRIPWIRE_API __declspec(dllimport)
#  endif
#else
#  define TRIPWIRE_API __attribute__((visibility("default")))
#endif

#ifdef __cplusplus
extern "C" {
#endif

typedef struct TripwireSLMConfig {
    int32_t vocab_size;
    int32_t hidden_dim;
    int32_t intermediate_dim;
    int32_t n_layers;
    int32_t n_heads;
    int32_t n_kv_heads;
    int32_t head_dim;
    int32_t max_seq_len;
    float rope_theta;
    float rms_norm_eps;
    int32_t lora_rank;
    float lora_alpha;
} TripwireSLMConfig;

typedef struct TripwireSLMHandle TripwireSLMHandle;

TRIPWIRE_API TripwireSLMHandle* tripwire_slm_create(void);
TRIPWIRE_API void tripwire_slm_destroy(TripwireSLMHandle* handle);
TRIPWIRE_API const char* tripwire_slm_last_error(TripwireSLMHandle* handle);

TRIPWIRE_API int32_t tripwire_slm_init_base_and_save_gguf(
    TripwireSLMHandle* handle,
    const TripwireSLMConfig* cfg,
    const char* gguf_path,
    const char* const* vocab_tokens,
    int32_t vocab_len,
    uint64_t seed
);

TRIPWIRE_API int32_t tripwire_slm_load_gguf(
    TripwireSLMHandle* handle,
    const char* gguf_path,
    int32_t allow_double_lora
);

TRIPWIRE_API int32_t tripwire_slm_init_lora(
    TripwireSLMHandle* handle,
    int32_t lora_rank,
    float lora_alpha,
    uint64_t seed
);

TRIPWIRE_API int32_t tripwire_slm_load_lora(
    TripwireSLMHandle* handle,
    const char* lora_path,
    int32_t allow_double_lora
);

TRIPWIRE_API int32_t tripwire_slm_save_lora(
    TripwireSLMHandle* handle,
    const char* lora_path
);

TRIPWIRE_API int32_t tripwire_slm_merge_and_save_gguf(
    TripwireSLMHandle* handle,
    const char* out_gguf_path,
    const char* const* vocab_tokens,
    int32_t vocab_len
);

TRIPWIRE_API int32_t tripwire_slm_eval_loss(
    TripwireSLMHandle* handle,
    const int32_t* input_ids,
    const int32_t* target_ids,
    int32_t batch_size,
    int32_t seq_len,
    float* out_loss
);

TRIPWIRE_API int32_t tripwire_slm_train_lora(
    TripwireSLMHandle* handle,
    const int32_t* input_ids,
    const int32_t* target_ids,
    int32_t batch_size,
    int32_t seq_len,
    int32_t steps,
    float lr,
    float* out_losses
);

TRIPWIRE_API int32_t tripwire_slm_reset_kv(TripwireSLMHandle* handle);

TRIPWIRE_API int32_t tripwire_slm_forward_step(
    TripwireSLMHandle* handle,
    int32_t token_id,
    int32_t pos,
    float* out_logits
);

TRIPWIRE_API int32_t tripwire_slm_sample_masked_argmax(
    float* logits,
    const uint8_t* allow_mask,
    int32_t vocab_size
);

TRIPWIRE_API int32_t tripwire_slm_is_merged(TripwireSLMHandle* handle);
TRIPWIRE_API int32_t tripwire_slm_has_lora(TripwireSLMHandle* handle);
TRIPWIRE_API int64_t tripwire_slm_param_count(TripwireSLMHandle* handle);

#ifdef __cplusplus
}
#endif

#endif /* TRIPWIRE_SLM_H */
