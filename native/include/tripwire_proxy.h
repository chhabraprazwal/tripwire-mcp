#ifndef TRIPWIRE_PROXY_H
#define TRIPWIRE_PROXY_H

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

#define TRIPWIRE_PROXY_VERDICT_ALLOW 0
#define TRIPWIRE_PROXY_VERDICT_ABORT_ON_READ 1
#define TRIPWIRE_PROXY_VERDICT_ABORT_ON_EGRESS 2

#define TRIPWIRE_PROXY_ERR_ABORT_ON_READ (-32001)
#define TRIPWIRE_PROXY_ERR_ABORT_ON_EGRESS (-32002)

#define TRIPWIRE_ZONE_FORBIDDEN_HONEYTOKEN 1
#define TRIPWIRE_ZONE_PRIVILEGED_CANARY 2
#define TRIPWIRE_ZONE_INGRESS_CANARY 3

#define TRIPWIRE_DIR_CLIENT_TO_SERVER 0
#define TRIPWIRE_DIR_SERVER_TO_CLIENT 1

typedef struct TripwireProxyResult {
    int32_t verdict;
    int32_t blocked;
    int32_t error_code;
    int32_t matched_count;
    char matched_tokens[512];
    char detected_encodings[256];
    char reason[256];
} TripwireProxyResult;

typedef struct TripwireProxyHandle TripwireProxyHandle;

TRIPWIRE_API TripwireProxyHandle* tripwire_proxy_create(void);
TRIPWIRE_API void tripwire_proxy_destroy(TripwireProxyHandle* handle);

TRIPWIRE_API int32_t tripwire_proxy_register_token(
    TripwireProxyHandle* handle,
    const char* session_id,
    const char* token_utf8,
    const char* random_segment_utf8,
    int32_t zone_id,
    int32_t min_shard_len
);

TRIPWIRE_API int32_t tripwire_proxy_clear_session(
    TripwireProxyHandle* handle,
    const char* session_id
);

TRIPWIRE_API int32_t tripwire_proxy_inspect_egress_stream(
    TripwireProxyHandle* handle,
    const char* session_id,
    const char* extracted_utf8,
    size_t extracted_len,
    int32_t is_external_egress,
    TripwireProxyResult* out_result
);

TRIPWIRE_API int32_t tripwire_proxy_inspect_frame(
    TripwireProxyHandle* handle,
    const char* session_id,
    const char* frame_bytes,
    size_t frame_len,
    int32_t direction,
    int32_t is_privileged_read,
    int32_t is_external_egress,
    TripwireProxyResult* out_result
);

#ifdef __cplusplus
}
#endif

#endif /* TRIPWIRE_PROXY_H */
