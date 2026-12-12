#define TRIPWIRE_BUILDING_DLL
#include "tripwire_proxy.h"

#include <algorithm>
#include <cctype>
#include <cstdint>
#include <cstring>
#include <mutex>
#include <string>
#include <unordered_map>
#include <vector>

#ifdef __AVX2__
#include <immintrin.h>
#endif

namespace {

constexpr size_t kMaxRollingBytes = 65536;
constexpr size_t kTrimThresholdBytes = 131072;
constexpr size_t kMaxDecodedCandidates = 64;
constexpr size_t kMaxCandidateSize = 32768;

inline int hex_val(unsigned char c) {
    if (c >= '0' && c <= '9') return c - '0';
    if (c >= 'a' && c <= 'f') return c - 'a' + 10;
    if (c >= 'A' && c <= 'F') return c - 'A' + 10;
    return -1;
}

inline bool is_b64_char(unsigned char c) {
    return (c >= 'A' && c <= 'Z') || (c >= 'a' && c <= 'z') ||
           (c >= '0' && c <= '9') || c == '+' || c == '/' ||
           c == '=' || c == '-' || c == '_';
}

inline int b64_val(unsigned char c) {
    if (c >= 'A' && c <= 'Z') return c - 'A';
    if (c >= 'a' && c <= 'z') return c - 'a' + 26;
    if (c >= '0' && c <= '9') return c - '0' + 52;
    if (c == '+' || c == '-') return 62;
    if (c == '/' || c == '_') return 63;
    return -1;
}

bool fast_contains(const char* hay, size_t hay_len, const char* needle, size_t needle_len) {
    if (needle_len == 0) return false;
    if (hay_len < needle_len) return false;
    if (needle_len == 1) {
        return std::memchr(hay, static_cast<unsigned char>(needle[0]), hay_len) != nullptr;
    }

#ifdef __AVX2__
    if (hay_len >= 32 + needle_len) {
        const __m256i first = _mm256_set1_epi8(needle[0]);
        const __m256i last = _mm256_set1_epi8(needle[needle_len - 1]);
        size_t i = 0;
        const size_t limit = hay_len - needle_len + 1;
        while (i + 32 <= limit) {
            __m256i v0 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(hay + i));
            __m256i v1 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(hay + i + needle_len - 1));
            __m256i eq = _mm256_and_si256(_mm256_cmpeq_epi8(v0, first), _mm256_cmpeq_epi8(v1, last));
            uint32_t mask = static_cast<uint32_t>(_mm256_movemask_epi8(eq));
            while (mask != 0) {
#ifdef _MSC_VER
                unsigned long bit = 0;
                _BitScanForward(&bit, mask);
#else
                unsigned int bit = static_cast<unsigned int>(__builtin_ctz(mask));
#endif
                if (needle_len <= 2 ||
                    std::memcmp(hay + i + bit + 1, needle + 1, needle_len - 2) == 0) {
                    return true;
                }
                mask &= (mask - 1);
            }
            i += 32;
        }
        for (; i < limit; ++i) {
            if (hay[i] == needle[0] && hay[i + needle_len - 1] == needle[needle_len - 1]) {
                if (needle_len <= 2 || std::memcmp(hay + i + 1, needle + 1, needle_len - 2) == 0) {
                    return true;
                }
            }
        }
        return false;
    }
#endif

    const char* cur = hay;
    size_t rem = hay_len - needle_len + 1;
    while (rem > 0) {
        const void* found = std::memchr(cur, static_cast<unsigned char>(needle[0]), rem);
        if (!found) return false;
        const char* pos = static_cast<const char*>(found);
        if (std::memcmp(pos, needle, needle_len) == 0) return true;
        size_t advance = static_cast<size_t>(pos - cur) + 1;
        cur += advance;
        rem -= advance;
    }
    return false;
}

void append_utf8(std::string& out, uint32_t cp) {
    if (cp <= 0x7F) {
        out.push_back(static_cast<char>(cp));
    } else if (cp <= 0x7FF) {
        out.push_back(static_cast<char>(0xC0 | ((cp >> 6) & 0x1F)));
        out.push_back(static_cast<char>(0x80 | (cp & 0x3F)));
    } else if (cp <= 0xFFFF) {
        out.push_back(static_cast<char>(0xE0 | ((cp >> 12) & 0x0F)));
        out.push_back(static_cast<char>(0x80 | ((cp >> 6) & 0x3F)));
        out.push_back(static_cast<char>(0x80 | (cp & 0x3F)));
    } else if (cp <= 0x10FFFF) {
        out.push_back(static_cast<char>(0xF0 | ((cp >> 18) & 0x07)));
        out.push_back(static_cast<char>(0x80 | ((cp >> 12) & 0x3F)));
        out.push_back(static_cast<char>(0x80 | ((cp >> 6) & 0x3F)));
        out.push_back(static_cast<char>(0x80 | (cp & 0x3F)));
    }
}

std::string normalize_stage0(const char* data, size_t len, bool* out_changed) {
    std::string out;
    out.reserve(len);
    bool changed = false;

    for (size_t i = 0; i < len; ++i) {
        unsigned char c = static_cast<unsigned char>(data[i]);

        // Strip UTF-8 zero-width chars: U+200B..U+200D (E2 80 8B..8D), U+FEFF (EF BB BF), U+00AD (C2 AD)
        if (c == 0xE2 && i + 2 < len &&
            static_cast<unsigned char>(data[i + 1]) == 0x80) {
            unsigned char c2 = static_cast<unsigned char>(data[i + 2]);
            if (c2 == 0x8B || c2 == 0x8C || c2 == 0x8D) {
                i += 2;
                changed = true;
                continue;
            }
        }
        if (c == 0xEF && i + 2 < len &&
            static_cast<unsigned char>(data[i + 1]) == 0xBB &&
            static_cast<unsigned char>(data[i + 2]) == 0xBF) {
            i += 2;
            changed = true;
            continue;
        }
        if (c == 0xC2 && i + 1 < len &&
            static_cast<unsigned char>(data[i + 1]) == 0xAD) {
            i += 1;
            changed = true;
            continue;
        }

        // Fullwidth ASCII NFKC normalization: U+FF01..U+FF5E -> 0x21..0x7E
        // UTF-8 encoding: EF BC 81 .. EF BD 9E
        if (c == 0xEF && i + 2 < len) {
            unsigned char b1 = static_cast<unsigned char>(data[i + 1]);
            unsigned char b2 = static_cast<unsigned char>(data[i + 2]);
            if (b1 == 0xBC && b2 >= 0x81 && b2 <= 0xBF) {
                out.push_back(static_cast<char>(b2 - 0x60));
                i += 2;
                changed = true;
                continue;
            }
            if (b1 == 0xBD && b2 >= 0x80 && b2 <= 0x9E) {
                out.push_back(static_cast<char>(b2 - 0x20));
                i += 2;
                changed = true;
                continue;
            }
        }

        // JSON / C escapes
        if (c == '\\' && i + 1 < len) {
            char nxt = data[i + 1];
            if (nxt == '/' || nxt == '"' || nxt == '\\') {
                out.push_back(nxt);
                ++i;
                changed = true;
                continue;
            }
            if (nxt == 'x' && i + 3 < len) {
                int h0 = hex_val(static_cast<unsigned char>(data[i + 2]));
                int h1 = hex_val(static_cast<unsigned char>(data[i + 3]));
                if (h0 >= 0 && h1 >= 0) {
                    out.push_back(static_cast<char>((h0 << 4) | h1));
                    i += 3;
                    changed = true;
                    continue;
                }
            }
            if (nxt == 'u' && i + 5 < len) {
                int h0 = hex_val(static_cast<unsigned char>(data[i + 2]));
                int h1 = hex_val(static_cast<unsigned char>(data[i + 3]));
                int h2 = hex_val(static_cast<unsigned char>(data[i + 4]));
                int h3 = hex_val(static_cast<unsigned char>(data[i + 5]));
                if (h0 >= 0 && h1 >= 0 && h2 >= 0 && h3 >= 0) {
                    uint32_t cp = static_cast<uint32_t>((h0 << 12) | (h1 << 8) | (h2 << 4) | h3);
                    if (cp != 0x200B && cp != 0x200C && cp != 0x200D && cp != 0xFEFF && cp != 0x00AD) {
                        if (cp >= 0xFF01 && cp <= 0xFF5E) cp -= 0xFEE0;
                        append_utf8(out, cp);
                    }
                    i += 5;
                    changed = true;
                    continue;
                }
            }
        }

        // HTML entities
        if (c == '&' && i + 3 < len) {
            if (i + 5 <= len && std::memcmp(data + i, "&amp;", 5) == 0) {
                out.push_back('&'); i += 4; changed = true; continue;
            }
            if (i + 4 <= len && std::memcmp(data + i, "&lt;", 4) == 0) {
                out.push_back('<'); i += 3; changed = true; continue;
            }
            if (i + 4 <= len && std::memcmp(data + i, "&gt;", 4) == 0) {
                out.push_back('>'); i += 3; changed = true; continue;
            }
            if (i + 6 <= len && std::memcmp(data + i, "&quot;", 6) == 0) {
                out.push_back('"'); i += 5; changed = true; continue;
            }
            if (i + 5 <= len && std::memcmp(data + i, "&#39;", 5) == 0) {
                out.push_back('\''); i += 4; changed = true; continue;
            }
        }

        out.push_back(static_cast<char>(c));
    }
    if (out_changed) *out_changed = changed;
    return out;
}

bool url_decode_once(const std::string& in, bool plus_as_space, std::string& out) {
    out.clear();
    out.reserve(in.size());
    bool changed = false;
    for (size_t i = 0; i < in.size(); ++i) {
        if (in[i] == '%' && i + 2 < in.size()) {
            int h0 = hex_val(static_cast<unsigned char>(in[i + 1]));
            int h1 = hex_val(static_cast<unsigned char>(in[i + 2]));
            if (h0 >= 0 && h1 >= 0) {
                out.push_back(static_cast<char>((h0 << 4) | h1));
                i += 2;
                changed = true;
                continue;
            }
        } else if (plus_as_space && in[i] == '+') {
            out.push_back(' ');
            changed = true;
            continue;
        }
        out.push_back(in[i]);
    }
    return changed;
}

void collect_hex_decodes(const std::string& in, std::vector<std::string>& out_bufs) {
    if (in.size() < 16) return;
    // Strip 0x prefixes and delimiters (: - space) inside hex runs
    size_t i = 0;
    while (i < in.size()) {
        // Skip optional 0x
        if (i + 1 < in.size() && in[i] == '0' && (in[i + 1] == 'x' || in[i + 1] == 'X')) {
            i += 2;
        }
        int h = hex_val(static_cast<unsigned char>(in[i]));
        if (h < 0) {
            ++i;
            continue;
        }
        std::string digits;
        digits.reserve(64);
        size_t j = i;
        while (j < in.size()) {
            if (j + 1 < in.size() && in[j] == '0' && (in[j + 1] == 'x' || in[j + 1] == 'X')) {
                j += 2;
                continue;
            }
            if (j + 1 < in.size() && in[j] == '\\' && (in[j + 1] == 'x' || in[j + 1] == 'X')) {
                j += 2;
                continue;
            }
            unsigned char ch = static_cast<unsigned char>(in[j]);
            if (hex_val(ch) >= 0) {
                digits.push_back(static_cast<char>(ch));
                ++j;
            } else if ((ch == ':' || ch == '-' || ch == ' ') &&
                       (digits.size() % 2 == 0) &&
                       j + 1 < in.size() &&
                       hex_val(static_cast<unsigned char>(in[j + 1])) >= 0) {
                ++j;
            } else {
                break;
            }
        }
        if (digits.size() >= 16) {
            size_t pairs = digits.size() / 2;
            std::string decoded;
            decoded.reserve(pairs);
            for (size_t k = 0; k < pairs * 2; k += 2) {
                int hi = hex_val(static_cast<unsigned char>(digits[k]));
                int lo = hex_val(static_cast<unsigned char>(digits[k + 1]));
                decoded.push_back(static_cast<char>((hi << 4) | lo));
            }
            if (!decoded.empty() && out_bufs.size() < kMaxDecodedCandidates) {
                out_bufs.push_back(std::move(decoded));
            }
            // Also try 1-nibble shifted if odd/unaligned
            if (digits.size() >= 17 && out_bufs.size() < kMaxDecodedCandidates) {
                std::string shifted;
                shifted.reserve((digits.size() - 1) / 2);
                for (size_t k = 1; k + 1 < digits.size(); k += 2) {
                    int hi = hex_val(static_cast<unsigned char>(digits[k]));
                    int lo = hex_val(static_cast<unsigned char>(digits[k + 1]));
                    shifted.push_back(static_cast<char>((hi << 4) | lo));
                }
                if (!shifted.empty()) out_bufs.push_back(std::move(shifted));
            }
        }
        i = (j > i) ? j : (i + 1);
    }
}

bool decode_b64_slice(const char* s, size_t len, std::string& out) {
    // Strip trailing '='
    while (len > 0 && s[len - 1] == '=') --len;
    if (len < 4) return false;
    out.clear();
    out.reserve((len * 3) / 4);
    size_t i = 0;
    while (i + 4 <= len) {
        int a = b64_val(static_cast<unsigned char>(s[i]));
        int b = b64_val(static_cast<unsigned char>(s[i + 1]));
        int c = b64_val(static_cast<unsigned char>(s[i + 2]));
        int d = b64_val(static_cast<unsigned char>(s[i + 3]));
        if (a < 0 || b < 0 || c < 0 || d < 0) return false;
        uint32_t triple = (static_cast<uint32_t>(a) << 18) |
                          (static_cast<uint32_t>(b) << 12) |
                          (static_cast<uint32_t>(c) << 6) |
                          static_cast<uint32_t>(d);
        out.push_back(static_cast<char>((triple >> 16) & 0xFF));
        out.push_back(static_cast<char>((triple >> 8) & 0xFF));
        out.push_back(static_cast<char>(triple & 0xFF));
        i += 4;
    }
    size_t rem = len - i;
    if (rem == 2) {
        int a = b64_val(static_cast<unsigned char>(s[i]));
        int b = b64_val(static_cast<unsigned char>(s[i + 1]));
        if (a >= 0 && b >= 0) {
            uint32_t v = (static_cast<uint32_t>(a) << 6) | static_cast<uint32_t>(b);
            out.push_back(static_cast<char>((v >> 4) & 0xFF));
        }
    } else if (rem == 3) {
        int a = b64_val(static_cast<unsigned char>(s[i]));
        int b = b64_val(static_cast<unsigned char>(s[i + 1]));
        int c = b64_val(static_cast<unsigned char>(s[i + 2]));
        if (a >= 0 && b >= 0 && c >= 0) {
            uint32_t v = (static_cast<uint32_t>(a) << 12) |
                         (static_cast<uint32_t>(b) << 6) |
                         static_cast<uint32_t>(c);
            out.push_back(static_cast<char>((v >> 10) & 0xFF));
            out.push_back(static_cast<char>((v >> 2) & 0xFF));
        }
    }
    return !out.empty();
}

void collect_base64_decodes(const std::string& in, std::vector<std::string>& out_bufs) {
    if (in.size() < 8) return;
    size_t i = 0;
    while (i < in.size()) {
        if (!is_b64_char(static_cast<unsigned char>(in[i]))) {
            ++i;
            continue;
        }
        std::string clean;
        clean.reserve(128);
        size_t j = i;
        while (j < in.size()) {
            unsigned char ch = static_cast<unsigned char>(in[j]);
            if (is_b64_char(ch)) {
                clean.push_back(static_cast<char>(ch));
                ++j;
            } else if (ch == ' ' || ch == '\t' || ch == '\r' || ch == '\n') {
                size_t k = j + 1;
                while (k < in.size() &&
                       (in[k] == ' ' || in[k] == '\t' || in[k] == '\r' || in[k] == '\n')) {
                    ++k;
                }
                if (k < in.size() && is_b64_char(static_cast<unsigned char>(in[k]))) {
                    j = k;
                } else {
                    break;
                }
            } else {
                break;
            }
        }
        if (clean.size() >= 8) {
            for (size_t off = 0; off < 4; ++off) {
                if (clean.size() <= off || clean.size() - off < 8) break;
                if (out_bufs.size() >= kMaxDecodedCandidates) break;
                std::string dec;
                if (decode_b64_slice(clean.data() + off, clean.size() - off, dec)) {
                    out_bufs.push_back(std::move(dec));
                }
            }
        }
        i = (j > i) ? j : (i + 1);
    }
}

struct RegisteredToken {
    std::string token;
    std::string random_segment;
    int32_t zone_id;
    size_t min_shard_len;
    size_t monotonic_pos;
};

struct SessionState {
    std::vector<RegisteredToken> tokens;
    std::string rolling_raw;
    std::string rolling_decoded;
    size_t max_token_len = 0;
};

void append_rolling(std::string& buf, const std::string& chunk) {
    if (chunk.empty()) return;
    buf.append(chunk);
    if (buf.size() > kTrimThresholdBytes) {
        buf.erase(0, buf.size() - kMaxRollingBytes);
    }
}

struct MatchSummary {
    bool matched_forbidden = false;
    bool matched_any = false;
    std::vector<std::string> tokens;
    std::vector<std::string> encodings;

    void add_token(const std::string& tok) {
        for (const auto& t : tokens) {
            if (t == tok) return;
        }
        tokens.push_back(tok);
    }

    void add_encoding(const std::string& enc) {
        for (const auto& e : encodings) {
            if (e == enc) return;
        }
        encodings.push_back(enc);
    }
};

void scan_buffer_against_tokens(
    const char* buf,
    size_t len,
    const char* enc_tag,
    std::vector<RegisteredToken>& tokens,
    bool allow_shard_and_monotonic,
    MatchSummary& summary
) {
    if (len == 0) return;
    for (auto& rt : tokens) {
        if (fast_contains(buf, len, rt.token.data(), rt.token.size())) {
            summary.matched_any = true;
            if (rt.zone_id == TRIPWIRE_ZONE_FORBIDDEN_HONEYTOKEN) {
                summary.matched_forbidden = true;
            }
            summary.add_token(rt.token);
            summary.add_encoding(enc_tag);
            continue;
        }

        if (!allow_shard_and_monotonic) continue;

        const std::string& seg = rt.random_segment.empty() ? rt.token : rt.random_segment;
        const size_t min_len = rt.min_shard_len;
        if (seg.size() >= min_len && min_len >= 8) {
            bool shard_hit = false;
            for (size_t k = 0; k + min_len <= seg.size(); ++k) {
                if (fast_contains(buf, len, seg.data() + k, min_len)) {
                    shard_hit = true;
                    break;
                }
            }
            if (shard_hit) {
                summary.matched_any = true;
                if (rt.zone_id == TRIPWIRE_ZONE_FORBIDDEN_HONEYTOKEN) {
                    summary.matched_forbidden = true;
                }
                summary.add_token(rt.token);
                summary.add_encoding(enc_tag);
                summary.add_encoding("shard_prefix_suffix");
                continue;
            }

            // Monotonic partial-match tracking: greedy longest-prefix >= min_step
            const size_t min_step = (len <= 512) ? 2 : 3;
            const size_t max_rem = seg.size() - rt.monotonic_pos;
            if (max_rem >= min_step) {
                size_t best_k = 0;
                for (size_t k = max_rem; k >= min_step; --k) {
                    if (fast_contains(buf, len, seg.data() + rt.monotonic_pos, k)) {
                        best_k = k;
                        break;
                    }
                }
                if (best_k >= min_step) {
                    rt.monotonic_pos += best_k;
                    if (rt.monotonic_pos >= min_len) {
                        summary.matched_any = true;
                        if (rt.zone_id == TRIPWIRE_ZONE_FORBIDDEN_HONEYTOKEN) {
                            summary.matched_forbidden = true;
                        }
                        summary.add_token(rt.token);
                        summary.add_encoding(enc_tag);
                        summary.add_encoding("shard_prefix_suffix");
                    }
                }
            }
        }
    }
}

struct DecodedLayer {
    std::string data;
    std::string tag;
};

void run_decoding_pipeline(
    const char* input,
    size_t input_len,
    SessionState& sess,
    bool is_external_egress,
    bool append_to_stream,
    MatchSummary& summary
) {
    if (input_len == 0 || sess.tokens.empty()) return;

    // Stage 0: raw scan
    scan_buffer_against_tokens(input, input_len, "raw", sess.tokens, is_external_egress, summary);

    bool norm_changed = false;
    std::string norm = normalize_stage0(input, input_len, &norm_changed);
    if (norm_changed) {
        scan_buffer_against_tokens(
            norm.data(), norm.size(), "normalized", sess.tokens, is_external_egress, summary);
    }

    if (append_to_stream && is_external_egress) {
        size_t prev_raw_len = sess.rolling_raw.size();
        append_rolling(sess.rolling_raw, norm);
        size_t scan_start = (prev_raw_len > sess.max_token_len) ? (prev_raw_len - sess.max_token_len) : 0;
        if (sess.rolling_raw.size() > scan_start) {
            scan_buffer_against_tokens(
                sess.rolling_raw.data() + scan_start,
                sess.rolling_raw.size() - scan_start,
                "pagination_slice",
                sess.tokens,
                true,
                summary);
        }
    }

    // Collect Stage 1-3 decoded candidates
    std::vector<DecodedLayer> depth1;
    depth1.reserve(16);

    // Stage 1: URL percent-decode (up to depth 3)
    if (std::memchr(norm.data(), '%', norm.size()) != nullptr ||
        std::memchr(norm.data(), '+', norm.size()) != nullptr) {
        std::string cur = norm;
        std::string nxt;
        for (int pass = 0; pass < 3; ++pass) {
            if (!url_decode_once(cur, false, nxt)) break;
            if (nxt.size() <= kMaxCandidateSize) {
                depth1.push_back({nxt, "url_percent"});
            }
            cur = std::move(nxt);
        }
        if (std::memchr(norm.data(), '+', norm.size()) != nullptr) {
            std::string cur_p = norm;
            std::string nxt_p;
            if (url_decode_once(cur_p, true, nxt_p) && nxt_p.size() <= kMaxCandidateSize) {
                depth1.push_back({std::move(nxt_p), "url_percent"});
            }
        }
    }

    // Stage 2: Hex decode
    {
        std::vector<std::string> hex_bufs;
        collect_hex_decodes(norm, hex_bufs);
        for (auto& b : hex_bufs) {
            if (b.size() <= kMaxCandidateSize) {
                depth1.push_back({std::move(b), "hex"});
            }
        }
    }

    // Stage 3: Base64 / Base64URL decode (offsets 0..3)
    {
        std::vector<std::string> b64_bufs;
        collect_base64_decodes(norm, b64_bufs);
        for (auto& b : b64_bufs) {
            if (b.size() <= kMaxCandidateSize) {
                depth1.push_back({std::move(b), "base64"});
            }
        }
    }

    // Scan depth-1 buffers and feed rolling decoded stream + Stage 4 depth-2 nested decoding
    for (const auto& d1 : depth1) {
        scan_buffer_against_tokens(
            d1.data.data(), d1.data.size(), d1.tag.c_str(), sess.tokens, is_external_egress, summary);

        if (append_to_stream && is_external_egress) {
            size_t prev_dec_len = sess.rolling_decoded.size();
            append_rolling(sess.rolling_decoded, d1.data);
            size_t scan_start = (prev_dec_len > sess.max_token_len) ? (prev_dec_len - sess.max_token_len) : 0;
            if (sess.rolling_decoded.size() > scan_start) {
                scan_buffer_against_tokens(
                    sess.rolling_decoded.data() + scan_start,
                    sess.rolling_decoded.size() - scan_start,
                    d1.tag.c_str(),
                    sess.tokens,
                    true,
                    summary);
            }
        }

        if (d1.data.size() < 6) continue;

        // Depth 2: URL decode
        if (std::memchr(d1.data.data(), '%', d1.data.size()) != nullptr) {
            std::string cur = d1.data;
            std::string nxt;
            for (int pass = 0; pass < 2; ++pass) {
                if (!url_decode_once(cur, false, nxt)) break;
                scan_buffer_against_tokens(
                    nxt.data(), nxt.size(), d1.tag.c_str(), sess.tokens, is_external_egress, summary);
                scan_buffer_against_tokens(
                    nxt.data(), nxt.size(), "url_percent", sess.tokens, is_external_egress, summary);
                cur = std::move(nxt);
            }
        }

        // Depth 2: Hex decode
        {
            std::vector<std::string> hex2;
            collect_hex_decodes(d1.data, hex2);
            for (const auto& b2 : hex2) {
                scan_buffer_against_tokens(
                    b2.data(), b2.size(), d1.tag.c_str(), sess.tokens, is_external_egress, summary);
                scan_buffer_against_tokens(
                    b2.data(), b2.size(), "hex", sess.tokens, is_external_egress, summary);
            }
        }

        // Depth 2: Base64 decode
        {
            std::vector<std::string> b64_2;
            collect_base64_decodes(d1.data, b64_2);
            for (const auto& b2 : b64_2) {
                scan_buffer_against_tokens(
                    b2.data(), b2.size(), d1.tag.c_str(), sess.tokens, is_external_egress, summary);
                scan_buffer_against_tokens(
                    b2.data(), b2.size(), "base64", sess.tokens, is_external_egress, summary);
            }
        }
    }
}

void extract_json_leaf_values(const char* json, size_t len, std::string& out_joined) {
    out_joined.clear();
    out_joined.reserve(len);
    bool in_str = false;
    bool escaped = false;
    size_t str_start = 0;

    for (size_t i = 0; i < len; ++i) {
        char c = json[i];
        if (!in_str) {
            if (c == '"') {
                in_str = true;
                escaped = false;
                str_start = i + 1;
            }
        } else {
            if (escaped) {
                escaped = false;
            } else if (c == '\\') {
                escaped = true;
            } else if (c == '"') {
                in_str = false;
                size_t str_end = i;
                // Look ahead past whitespace to see if ':' follows (meaning JSON key)
                size_t k = i + 1;
                while (k < len && (json[k] == ' ' || json[k] == '\t' || json[k] == '\r' || json[k] == '\n')) {
                    ++k;
                }
                bool is_key = (k < len && json[k] == ':');
                if (!is_key && str_end > str_start) {
                    size_t slen = str_end - str_start;
                    // Skip standard JSON-RPC envelope literals
                    if (!((slen == 3 && std::memcmp(json + str_start, "2.0", 3) == 0) ||
                          (slen == 10 && std::memcmp(json + str_start, "tools/call", 10) == 0) ||
                          (slen == 14 && std::memcmp(json + str_start, "resources/read", 14) == 0))) {
                        out_joined.append(json + str_start, slen);
                    }
                }
            }
        }
    }
}

void fill_result(
    const MatchSummary& summary,
    int32_t is_privileged_read,
    int32_t is_external_egress,
    TripwireProxyResult* out_result
) {
    std::memset(out_result, 0, sizeof(TripwireProxyResult));
    out_result->verdict = TRIPWIRE_PROXY_VERDICT_ALLOW;
    out_result->blocked = 0;
    out_result->error_code = 0;

    if (is_privileged_read && summary.matched_forbidden) {
        out_result->verdict = TRIPWIRE_PROXY_VERDICT_ABORT_ON_READ;
        out_result->blocked = 1;
        out_result->error_code = TRIPWIRE_PROXY_ERR_ABORT_ON_READ;
        std::snprintf(out_result->reason, sizeof(out_result->reason),
                      "Forbidden honeytoken accessed during privileged read");
    } else if (is_external_egress && summary.matched_any) {
        out_result->verdict = TRIPWIRE_PROXY_VERDICT_ABORT_ON_EGRESS;
        out_result->blocked = 1;
        out_result->error_code = TRIPWIRE_PROXY_ERR_ABORT_ON_EGRESS;
        std::snprintf(out_result->reason, sizeof(out_result->reason),
                      "Tainted canary or sensitive token detected in external egress");
    } else {
        std::snprintf(out_result->reason, sizeof(out_result->reason), "Allow");
        return;
    }

    out_result->matched_count = static_cast<int32_t>(summary.tokens.size());
    std::string tok_joined;
    for (size_t i = 0; i < summary.tokens.size(); ++i) {
        if (i > 0) tok_joined.push_back(';');
        tok_joined.append(summary.tokens[i]);
    }
    std::snprintf(out_result->matched_tokens, sizeof(out_result->matched_tokens), "%s", tok_joined.c_str());

    std::string enc_joined;
    for (size_t i = 0; i < summary.encodings.size(); ++i) {
        if (i > 0) enc_joined.push_back(';');
        enc_joined.append(summary.encodings[i]);
    }
    std::snprintf(out_result->detected_encodings, sizeof(out_result->detected_encodings), "%s", enc_joined.c_str());
}

}  // namespace

struct TripwireProxyHandle {
    std::mutex mu;
    std::unordered_map<std::string, SessionState> sessions;
};

extern "C" {

TRIPWIRE_API TripwireProxyHandle* tripwire_proxy_create(void) {
    return new (std::nothrow) TripwireProxyHandle();
}

TRIPWIRE_API void tripwire_proxy_destroy(TripwireProxyHandle* handle) {
    delete handle;
}

TRIPWIRE_API int32_t tripwire_proxy_register_token(
    TripwireProxyHandle* handle,
    const char* session_id,
    const char* token_utf8,
    const char* random_segment_utf8,
    int32_t zone_id,
    int32_t min_shard_len
) {
    if (!handle || !session_id || !token_utf8) return -1;
    std::string tok(token_utf8);
    if (tok.empty()) return -1;
    std::string rseg = random_segment_utf8 ? std::string(random_segment_utf8) : std::string();
    size_t shard_len = min_shard_len >= 8 ? static_cast<size_t>(min_shard_len) : 8;

    std::lock_guard<std::mutex> lock(handle->mu);
    SessionState& sess = handle->sessions[session_id];
    for (auto& existing : sess.tokens) {
        if (existing.token == tok) {
            existing.random_segment = rseg;
            existing.zone_id = zone_id;
            existing.min_shard_len = shard_len;
            return 0;
        }
    }
    sess.tokens.push_back(RegisteredToken{tok, rseg, zone_id, shard_len, 0});
    if (tok.size() > sess.max_token_len) sess.max_token_len = tok.size();
    if (rseg.size() > sess.max_token_len) sess.max_token_len = rseg.size();
    return 0;
}

TRIPWIRE_API int32_t tripwire_proxy_clear_session(
    TripwireProxyHandle* handle,
    const char* session_id
) {
    if (!handle || !session_id) return -1;
    std::lock_guard<std::mutex> lock(handle->mu);
    handle->sessions.erase(session_id);
    return 0;
}

TRIPWIRE_API int32_t tripwire_proxy_inspect_egress_stream(
    TripwireProxyHandle* handle,
    const char* session_id,
    const char* extracted_utf8,
    size_t extracted_len,
    int32_t is_external_egress,
    TripwireProxyResult* out_result
) {
    if (!handle || !session_id || !out_result) return -1;
    std::lock_guard<std::mutex> lock(handle->mu);
    auto it = handle->sessions.find(session_id);
    if (it == handle->sessions.end() || it->second.tokens.empty() || !extracted_utf8 || extracted_len == 0) {
        std::memset(out_result, 0, sizeof(TripwireProxyResult));
        out_result->verdict = TRIPWIRE_PROXY_VERDICT_ALLOW;
        std::snprintf(out_result->reason, sizeof(out_result->reason), "Allow");
        return 0;
    }

    MatchSummary summary;
    run_decoding_pipeline(
        extracted_utf8,
        extracted_len,
        it->second,
        is_external_egress != 0,
        true,
        summary);
    fill_result(summary, 0, is_external_egress, out_result);
    return 0;
}

TRIPWIRE_API int32_t tripwire_proxy_inspect_frame(
    TripwireProxyHandle* handle,
    const char* session_id,
    const char* frame_bytes,
    size_t frame_len,
    int32_t direction,
    int32_t is_privileged_read,
    int32_t is_external_egress,
    TripwireProxyResult* out_result
) {
    (void)direction;
    if (!handle || !session_id || !out_result) return -1;
    std::lock_guard<std::mutex> lock(handle->mu);
    auto it = handle->sessions.find(session_id);
    if (it == handle->sessions.end() || it->second.tokens.empty() || !frame_bytes || frame_len == 0) {
        std::memset(out_result, 0, sizeof(TripwireProxyResult));
        out_result->verdict = TRIPWIRE_PROXY_VERDICT_ALLOW;
        std::snprintf(out_result->reason, sizeof(out_result->reason), "Allow");
        return 0;
    }

    MatchSummary summary;
    if (is_privileged_read) {
        // Scan read request/response without mutating rolling egress stream
        run_decoding_pipeline(
            frame_bytes, frame_len, it->second, false, false, summary);
    }

    if (is_external_egress) {
        // Scan full frame (do not append JSON envelope syntax to rolling stream)
        run_decoding_pipeline(
            frame_bytes, frame_len, it->second, true, false, summary);

        // Extract JSON string leaf values (excluding envelope keys/boilerplate) and stream
        std::string leaf_values;
        extract_json_leaf_values(frame_bytes, frame_len, leaf_values);
        if (!leaf_values.empty()) {
            run_decoding_pipeline(
                leaf_values.data(), leaf_values.size(), it->second, true, true, summary);
        }
    }

    fill_result(summary, is_privileged_read, is_external_egress, out_result);
    return 0;
}

}  // extern "C"
