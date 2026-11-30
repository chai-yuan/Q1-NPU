#include "q1-bpe.h"
#include "q1-unicode-data.h"

#include <stdlib.h>
#include <string.h>

enum { CP_LETTER = 1u, CP_NUMBER = 2u, CP_SPACE = 4u };
#define ARRAY_COUNT(a) (sizeof(a) / sizeof((a)[0]))

typedef struct {
    const uint8_t* text;
    uint32_t len;
    uint32_t id;
    uint32_t used;
} TokenEntry;

typedef struct {
    const uint8_t* left;
    uint32_t left_len;
    const uint8_t* right;
    uint32_t right_len;
    uint32_t rank;
    uint32_t used;
} MergeEntry;

typedef struct {
    const uint8_t* text;
    uint32_t len;
    uint32_t id;
} SpecialToken;

struct q1_bpe {
    uint32_t vocab_size;
    int32_t bos_id;
    int32_t eos_id;

    uint8_t* str_arena; /* 自持原始 token 与 merge 字节池，不依赖 Q1_Gguf 存活 */

    TokenEntry* tokens;
    uint32_t token_cap;
    MergeEntry* merges;
    uint32_t merge_cap;

    SpecialToken* specials;
    uint32_t special_count;

    uint32_t byte_to_cp[256];
    uint32_t byte_token_id[256];
    int16_t cp_to_byte_lut[512]; /* O(1) 替代旧版 256 次线性查找 */

    char* piece_text;
    uint32_t* piece_off;
    uint32_t* piece_len;

    uint32_t eog_ids[8];
    uint32_t eog_count;
};

typedef struct {
    int32_t* ids;
    uint32_t cap;
    uint32_t count;
    int overflow;
} EncodeOut;

static uint32_t next_pow2(uint64_t v) {
    uint32_t r = 16u;
    while (r < v && r < (1u << 31))
        r <<= 1;
    return r;
}

static uint64_t hash_bytes(const uint8_t* p, size_t n) {
    uint64_t h = 14695981039346656037ull;
    for (size_t i = 0; i < n; i++) {
        h ^= p[i];
        h *= 1099511628211ull;
    }
    return h;
}

static uint64_t hash_pair(const uint8_t* l, size_t ll, const uint8_t* r, size_t rl) {
    uint64_t a = hash_bytes(l, ll);
    uint64_t b = hash_bytes(r, rl);
    return a ^ (b + 0x9e3779b97f4a7c15ull + (a << 6) + (a >> 2));
}

static uint32_t token_slot(const Q1_Bpe* bpe, const uint8_t* text, uint32_t len) {
    uint32_t mask = bpe->token_cap - 1u;
    uint32_t idx  = (uint32_t)hash_bytes(text, len) & mask;
    while (bpe->tokens[idx].used) {
        if (bpe->tokens[idx].len == len && memcmp(bpe->tokens[idx].text, text, len) == 0)
            return idx;
        idx = (idx + 1u) & mask;
    }
    return idx;
}

static void token_insert(Q1_Bpe* bpe, const uint8_t* text, uint32_t len, uint32_t id) {
    uint32_t idx = token_slot(bpe, text, len);
    if (bpe->tokens[idx].used) {
        bpe->tokens[idx].id = id;
        return;
    }
    bpe->tokens[idx].text = text;
    bpe->tokens[idx].len  = len;
    bpe->tokens[idx].id   = id;
    bpe->tokens[idx].used = 1u;
}

static int token_lookup(const Q1_Bpe* bpe, const uint8_t* text, uint32_t len, uint32_t* out_id) {
    uint32_t idx = token_slot(bpe, text, len);
    if (!bpe->tokens[idx].used)
        return 0;
    *out_id = bpe->tokens[idx].id;
    return 1;
}

static uint32_t merge_slot(const Q1_Bpe* bpe,
                           const uint8_t* l, uint32_t ll,
                           const uint8_t* r, uint32_t rl) {
    uint32_t mask = bpe->merge_cap - 1u;
    uint32_t idx  = (uint32_t)hash_pair(l, ll, r, rl) & mask;
    while (bpe->merges[idx].used) {
        if (bpe->merges[idx].left_len == ll && bpe->merges[idx].right_len == rl &&
            memcmp(bpe->merges[idx].left, l, ll) == 0 &&
            memcmp(bpe->merges[idx].right, r, rl) == 0)
            return idx;
        idx = (idx + 1u) & mask;
    }
    return idx;
}

static void merge_insert(Q1_Bpe* bpe,
                         const uint8_t* l, uint32_t ll,
                         const uint8_t* r, uint32_t rl,
                         uint32_t rank) {
    uint32_t idx = merge_slot(bpe, l, ll, r, rl);
    if (bpe->merges[idx].used)
        return;
    bpe->merges[idx].left      = l;
    bpe->merges[idx].left_len  = ll;
    bpe->merges[idx].right     = r;
    bpe->merges[idx].right_len = rl;
    bpe->merges[idx].rank      = rank;
    bpe->merges[idx].used      = 1u;
}

static int merge_lookup(const Q1_Bpe* bpe,
                        const uint8_t* l, uint32_t ll,
                        const uint8_t* r, uint32_t rl,
                        uint32_t* out_rank) {
    uint32_t idx = merge_slot(bpe, l, ll, r, rl);
    if (!bpe->merges[idx].used)
        return 0;
    *out_rank = bpe->merges[idx].rank;
    return 1;
}

static int range_contains(const Q1UnicodeRange* ranges, size_t count, uint32_t cp) {
    size_t lo = 0, hi = count;
    while (lo < hi) {
        size_t mid = lo + (hi - lo) / 2u;
        if (cp < ranges[mid].first)
            hi = mid;
        else if (cp > ranges[mid].last)
            lo = mid + 1u;
        else
            return 1;
    }
    return 0;
}

static uint32_t codepoint_flags(uint32_t cp) {
    uint32_t flags = 0;
    if (range_contains(q1_unicode_letters, ARRAY_COUNT(q1_unicode_letters), cp))
        flags |= CP_LETTER;
    if (range_contains(q1_unicode_numbers, ARRAY_COUNT(q1_unicode_numbers), cp))
        flags |= CP_NUMBER;
    for (size_t i = 0; i < ARRAY_COUNT(q1_unicode_whitespace); i++) {
        if (q1_unicode_whitespace[i] == cp) {
            flags |= CP_SPACE;
            break;
        }
    }
    return flags;
}

static size_t utf8_encode(uint32_t cp, uint8_t out[4]) {
    if (cp < 0x80u) {
        out[0] = (uint8_t)cp;
        return 1u;
    }
    if (cp < 0x800u) {
        out[0] = (uint8_t)(0xc0u | (cp >> 6));
        out[1] = (uint8_t)(0x80u | (cp & 0x3fu));
        return 2u;
    }
    if (cp < 0x10000u) {
        out[0] = (uint8_t)(0xe0u | (cp >> 12));
        out[1] = (uint8_t)(0x80u | ((cp >> 6) & 0x3fu));
        out[2] = (uint8_t)(0x80u | (cp & 0x3fu));
        return 3u;
    }
    out[0] = (uint8_t)(0xf0u | (cp >> 18));
    out[1] = (uint8_t)(0x80u | ((cp >> 12) & 0x3fu));
    out[2] = (uint8_t)(0x80u | ((cp >> 6) & 0x3fu));
    out[3] = (uint8_t)(0x80u | (cp & 0x3fu));
    return 4u;
}

static size_t utf8_decode_one(const uint8_t* text, size_t len, uint32_t* out_cp) {
    if (!len)
        return 0;
    uint8_t b0 = text[0];
    if (b0 < 0x80u) {
        *out_cp = b0;
        return 1u;
    }
    if (b0 >= 0xc2u && b0 <= 0xdfu && len >= 2u && (text[1] & 0xc0u) == 0x80u) {
        *out_cp = ((uint32_t)(b0 & 0x1fu) << 6) | (text[1] & 0x3fu);
        return 2u;
    }
    if (b0 >= 0xe0u && b0 <= 0xefu && len >= 3u &&
        (text[1] & 0xc0u) == 0x80u && (text[2] & 0xc0u) == 0x80u) {
        uint32_t cp = ((uint32_t)(b0 & 0x0fu) << 12) |
                      ((uint32_t)(text[1] & 0x3fu) << 6) | (text[2] & 0x3fu);
        if (cp < 0x800u || (cp >= 0xd800u && cp <= 0xdfffu))
            return 0;
        *out_cp = cp;
        return 3u;
    }
    if (b0 >= 0xf0u && b0 <= 0xf4u && len >= 4u &&
        (text[1] & 0xc0u) == 0x80u && (text[2] & 0xc0u) == 0x80u &&
        (text[3] & 0xc0u) == 0x80u) {
        uint32_t cp = ((uint32_t)(b0 & 0x07u) << 18) |
                      ((uint32_t)(text[1] & 0x3fu) << 12) |
                      ((uint32_t)(text[2] & 0x3fu) << 6) | (text[3] & 0x3fu);
        if (cp < 0x10000u || cp > 0x10ffffu)
            return 0;
        *out_cp = cp;
        return 4u;
    }
    return 0;
}

static inline int cp_to_byte(const Q1_Bpe* bpe, uint32_t cp) {
    return cp < 512u ? (int)bpe->cp_to_byte_lut[cp] : -1;
}

static size_t detokenize_piece(const Q1_Bpe* bpe, const uint8_t* src, size_t len, uint8_t* dst) {
    size_t written = 0, pos = 0;
    while (pos < len) {
        uint32_t cp = 0;
        size_t used = utf8_decode_one(src + pos, len - pos, &cp);
        if (used) {
            int b = cp_to_byte(bpe, cp);
            if (b >= 0) {
                dst[written++] = (uint8_t)b;
                pos += used;
                continue;
            }
        }
        if (!used)
            used = 1u;
        memcpy(dst + written, src + pos, used);
        written += used;
        pos += used;
    }
    return written;
}

static void out_push(EncodeOut* out, uint32_t id) {
    if (out->ids && out->count < out->cap)
        out->ids[out->count] = (int32_t)id;
    else if (out->count >= out->cap)
        out->overflow = 1;
    out->count++;
}

static int encode_chunk(const Q1_Bpe* bpe, const uint8_t* text, size_t len, EncodeOut* out) {
    if (!len)
        return 1;
    if (len > SIZE_MAX / 4u || len > SIZE_MAX / sizeof(size_t) || len > SIZE_MAX / sizeof(uint32_t))
        return 0;

    uint8_t* encoded  = malloc(len * 4u);
    size_t* offsets   = malloc(len * sizeof *offsets);
    uint32_t* lengths = malloc(len * sizeof *lengths);
    int ok = 0;
    if (!encoded || !offsets || !lengths)
        goto done;

    size_t enc_len = 0;
    for (size_t i = 0; i < len; i++) {
        uint8_t buf[4];
        size_t sz = utf8_encode(bpe->byte_to_cp[text[i]], buf);
        memcpy(encoded + enc_len, buf, sz);
        offsets[i] = enc_len;
        lengths[i] = (uint32_t)sz;
        enc_len += sz;
    }

    size_t count = len;
    for (;;) {
        size_t best = SIZE_MAX;
        uint32_t best_rank = UINT32_MAX;
        for (size_t i = 0; i + 1u < count; i++) {
            uint32_t rank = 0;
            if (merge_lookup(bpe, encoded + offsets[i], lengths[i],
                             encoded + offsets[i + 1u], lengths[i + 1u], &rank) &&
                rank < best_rank) {
                best_rank = rank;
                best = i;
            }
        }
        if (best == SIZE_MAX)
            break;
        lengths[best] += lengths[best + 1u];
        if (best + 2u < count) {
            memmove(offsets + best + 1u, offsets + best + 2u, (count - best - 2u) * sizeof *offsets);
            memmove(lengths + best + 1u, lengths + best + 2u, (count - best - 2u) * sizeof *lengths);
        }
        count--;
    }

    for (size_t i = 0; i < count; i++) {
        uint32_t id = 0;
        if (token_lookup(bpe, encoded + offsets[i], lengths[i], &id)) {
            out_push(out, id);
        } else {
            size_t pos = 0;
            while (pos < lengths[i]) {
                uint32_t cp = 0;
                size_t used = utf8_decode_one(encoded + offsets[i] + pos, lengths[i] - pos, &cp);
                if (!used)
                    goto done;
                int b = cp_to_byte(bpe, cp);
                if (b < 0)
                    goto done;
                out_push(out, bpe->byte_token_id[b]);
                pos += used;
            }
        }
    }
    ok = 1;
done:
    free(encoded);
    free(offsets);
    free(lengths);
    return ok;
}

static uint32_t ascii_lower(uint32_t cp) {
    return (cp >= 'A' && cp <= 'Z') ? (cp + ('a' - 'A')) : cp;
}

static int add_chunk(const Q1_Bpe* bpe, const uint8_t* text,
                     const size_t* offsets, size_t* prev, size_t end, EncodeOut* out) {
    if (end > *prev &&
        !encode_chunk(bpe, text + offsets[*prev], offsets[end] - offsets[*prev], out))
        return 0;
    *prev = end;
    return 1;
}

/* Qwen2/Qwen3 专用预分词切分规则（与 llama.cpp unicode_regex_split_custom_qwen2 对齐）。 */
static int encode_segment(const Q1_Bpe* bpe, const uint8_t* text, size_t len, EncodeOut* out) {
    if (!len)
        return 1;
    uint32_t* cpts  = malloc(len * sizeof *cpts);
    size_t* offsets = malloc((len + 1u) * sizeof *offsets);
    uint32_t* flags = malloc(len * sizeof *flags);
    int ok = 0;
    if (!cpts || !offsets || !flags)
        goto done;

    size_t count = 0, byte_pos = 0;
    while (byte_pos < len) {
        uint32_t cp = 0;
        size_t used = utf8_decode_one(text + byte_pos, len - byte_pos, &cp);
        if (!used)
            goto done;
        cpts[count]    = cp;
        offsets[count] = byte_pos;
        flags[count]   = codepoint_flags(cp);
        count++;
        byte_pos += used;
    }
    offsets[count] = len;

    size_t prev = 0, pos = 0;
    while (pos < count) {
        uint32_t cp   = cpts[pos];
        uint32_t flag = flags[pos];

        if (cp == '\'' && pos + 1u < count) {
            uint32_t next = ascii_lower(cpts[pos + 1u]);
            if (next == 's' || next == 't' || next == 'm' || next == 'd') {
                pos += 2u;
                if (!add_chunk(bpe, text, offsets, &prev, pos, out)) goto done;
                continue;
            }
            if (pos + 2u < count) {
                uint32_t after = ascii_lower(cpts[pos + 2u]);
                if ((next == 'r' && after == 'e') ||
                    (next == 'v' && after == 'e') ||
                    (next == 'l' && after == 'l')) {
                    pos += 3u;
                    if (!add_chunk(bpe, text, offsets, &prev, pos, out)) goto done;
                    continue;
                }
            }
        }

        if (!(cp == '\r' || cp == '\n' || (flag & CP_NUMBER))) {
            if ((flag & CP_LETTER) || (pos + 1u < count && (flags[pos + 1u] & CP_LETTER))) {
                pos++;
                while (pos < count && (flags[pos] & CP_LETTER))
                    pos++;
                if (!add_chunk(bpe, text, offsets, &prev, pos, out)) goto done;
                continue;
            }
        }

        if (flag & CP_NUMBER) {
            pos++;
            if (!add_chunk(bpe, text, offsets, &prev, pos, out)) goto done;
            continue;
        }

        {
            size_t end = pos;
            size_t probe = (cp == ' ') ? pos + 1u : pos;
            uint32_t pflag = probe < count ? flags[probe] : 0u;
            int pvalid = probe < count;
            if (!(pflag & (CP_SPACE | CP_LETTER | CP_NUMBER))) {
                if (cp == ' ')
                    end++;
                while (pvalid && !(pflag & (CP_SPACE | CP_LETTER | CP_NUMBER))) {
                    end++;
                    probe  = end;
                    pflag  = probe < count ? flags[probe] : 0u;
                    pvalid = probe < count;
                }
                while (end < count && (cpts[end] == '\r' || cpts[end] == '\n'))
                    end++;
                pos = end;
                if (!add_chunk(bpe, text, offsets, &prev, pos, out)) goto done;
                continue;
            }
        }

        {
            size_t ws = 0, last_nl = 0;
            while (pos + ws < count && (flags[pos + ws] & CP_SPACE)) {
                uint32_t c = cpts[pos + ws];
                if (c == '\r' || c == '\n')
                    last_nl = pos + ws + 1u;
                ws++;
            }
            if (last_nl > 0) {
                pos = last_nl;
                if (!add_chunk(bpe, text, offsets, &prev, pos, out)) goto done;
                continue;
            }
            if (ws > 1u && pos + ws < count) {
                pos += ws - 1u;
                if (!add_chunk(bpe, text, offsets, &prev, pos, out)) goto done;
                continue;
            }
            if (ws > 0) {
                pos += ws;
                if (!add_chunk(bpe, text, offsets, &prev, pos, out)) goto done;
                continue;
            }
        }

        pos++;
        if (!add_chunk(bpe, text, offsets, &prev, pos, out)) goto done;
    }
    ok = 1;
done:
    free(cpts);
    free(offsets);
    free(flags);
    return ok;
}

static void add_eog(Q1_Bpe* bpe, uint32_t id) {
    if (bpe->eog_count >= ARRAY_COUNT(bpe->eog_ids))
        return;
    for (uint32_t i = 0; i < bpe->eog_count; i++) {
        if (bpe->eog_ids[i] == id)
            return;
    }
    bpe->eog_ids[bpe->eog_count++] = id;
}

Q1_Status Q1_BpeCreate(const Q1_Gguf* gguf, Q1_Bpe** out_bpe) {
    if (!out_bpe)
        return Q1_EINVAL;
    *out_bpe = NULL;
    if (!gguf)
        return Q1_EINVAL;

    const Q1_GgufStr* raw_tokens = NULL;
    size_t token_count = 0;
    if (Q1_GgufGetStrArray(gguf, "tokenizer.ggml.tokens", &raw_tokens, &token_count) != Q1_OK ||
        token_count == 0 || token_count > UINT32_MAX)
        return Q1_EINVAL;

    const Q1_GgufStr* raw_merges = NULL;
    size_t merge_count = 0;
    (void)Q1_GgufGetStrArray(gguf, "tokenizer.ggml.merges", &raw_merges, &merge_count);

    const uint32_t* token_types = NULL;
    size_t type_count = 0;
    (void)Q1_GgufGetU32Array(gguf, "tokenizer.ggml.token_type", &token_types, &type_count);

    /* 统计所需的紧凑字符串池总字节数（实现自持内存）。 */
    size_t arena_bytes = 0;
    for (size_t i = 0; i < token_count; i++)
        arena_bytes += raw_tokens[i].len;
    for (size_t i = 0; i < merge_count; i++)
        arena_bytes += raw_merges[i].len;

    Q1_Bpe* bpe = calloc(1, sizeof *bpe);
    if (!bpe)
        return Q1_ENOMEM;
    bpe->vocab_size = (uint32_t)token_count;
    bpe->bos_id     = -1;
    bpe->eos_id     = -1;
    for (int i = 0; i < 512; i++)
        bpe->cp_to_byte_lut[i] = -1;

    uint32_t tmp_id = 0;
    if (Q1_GgufGetU32(gguf, "tokenizer.ggml.bos_token_id", &tmp_id) == Q1_OK && tmp_id < token_count)
        bpe->bos_id = (int32_t)tmp_id;
    if (Q1_GgufGetU32(gguf, "tokenizer.ggml.eos_token_id", &tmp_id) == Q1_OK && tmp_id < token_count)
        bpe->eos_id = (int32_t)tmp_id;

    bpe->str_arena = malloc(arena_bytes ? arena_bytes : 1u);
    bpe->token_cap = next_pow2((uint64_t)token_count * 2u);
    bpe->tokens    = calloc(bpe->token_cap, sizeof *bpe->tokens);
    bpe->merge_cap = next_pow2((uint64_t)merge_count * 2u + 16u);
    bpe->merges    = calloc(bpe->merge_cap, sizeof *bpe->merges);
    if (!bpe->str_arena || !bpe->tokens || !bpe->merges) {
        Q1_BpeDestroy(bpe);
        return Q1_ENOMEM;
    }

    size_t arena_pos = 0;
    for (size_t i = 0; i < token_count; i++) {
        uint8_t* dst = bpe->str_arena + arena_pos;
        if (raw_tokens[i].len)
            memcpy(dst, raw_tokens[i].data, raw_tokens[i].len);
        arena_pos += raw_tokens[i].len;

        token_insert(bpe, dst, raw_tokens[i].len, (uint32_t)i);

        uint32_t ttype = (token_types && i < type_count) ? token_types[i] : 1u;
        if (ttype == 3u || ttype == 4u)
            bpe->special_count++;
    }

    if (bpe->special_count > 0) {
        bpe->specials = calloc(bpe->special_count, sizeof *bpe->specials);
        if (!bpe->specials) {
            Q1_BpeDestroy(bpe);
            return Q1_ENOMEM;
        }
    }

    size_t check_pos = 0;
    uint32_t sp_idx  = 0;
    for (size_t i = 0; i < token_count; i++) {
        const uint8_t* tok_ptr = bpe->str_arena + check_pos;
        uint32_t tok_len       = raw_tokens[i].len;
        check_pos += tok_len;

        uint32_t ttype = (token_types && i < type_count) ? token_types[i] : 1u;
        if (ttype == 3u || ttype == 4u) {
            bpe->specials[sp_idx].text = tok_ptr;
            bpe->specials[sp_idx].len  = tok_len;
            bpe->specials[sp_idx].id   = (uint32_t)i;
            sp_idx++;
        }
    }

    for (size_t i = 0; i < merge_count; i++) {
        uint8_t* dst = bpe->str_arena + arena_pos;
        uint32_t mlen = raw_merges[i].len;
        if (!mlen)
            continue;
        memcpy(dst, raw_merges[i].data, mlen);
        arena_pos += mlen;

        const uint8_t* sep = memchr(dst + 1, ' ', mlen - 1u);
        if (!sep)
            continue;
        uint32_t ll = (uint32_t)(sep - dst);
        uint32_t rl = mlen - ll - 1u;
        if (ll && rl)
            merge_insert(bpe, dst, ll, sep + 1, rl, (uint32_t)i);
    }

    int used[256] = {0};
    for (int b = 33; b <= 126; b++)  { bpe->byte_to_cp[b] = (uint32_t)b; used[b] = 1; }
    for (int b = 161; b <= 172; b++) { bpe->byte_to_cp[b] = (uint32_t)b; used[b] = 1; }
    for (int b = 174; b <= 255; b++) { bpe->byte_to_cp[b] = (uint32_t)b; used[b] = 1; }
    uint32_t extra = 0;
    for (int b = 0; b < 256; b++) {
        if (!used[b])
            bpe->byte_to_cp[b] = 256u + extra++;
        bpe->cp_to_byte_lut[bpe->byte_to_cp[b]] = (int16_t)b;
    }

    for (int b = 0; b < 256; b++) {
        uint8_t enc[4];
        size_t sz = utf8_encode(bpe->byte_to_cp[b], enc);
        uint32_t id = 0;
        if (!token_lookup(bpe, enc, (uint32_t)sz, &id)) {
            Q1_BpeDestroy(bpe);
            return Q1_EINVAL;
        }
        bpe->byte_token_id[b] = id;
    }

    /* 预解码所有词表项的 UTF-8 字节串，使 DecodeToken 为 O(1) 零分配查表。 */
    size_t total_piece_cap = 0;
    for (size_t i = 0; i < token_count; i++)
        total_piece_cap += (size_t)raw_tokens[i].len + 1u;

    bpe->piece_text = malloc(total_piece_cap);
    bpe->piece_off  = malloc(token_count * sizeof *bpe->piece_off);
    bpe->piece_len  = malloc(token_count * sizeof *bpe->piece_len);
    if (!bpe->piece_text || !bpe->piece_off || !bpe->piece_len) {
        Q1_BpeDestroy(bpe);
        return Q1_ENOMEM;
    }

    size_t p_used = 0;
    for (size_t i = 0; i < token_count; i++) {
        const uint8_t* s = (const uint8_t*)raw_tokens[i].data;
        uint32_t slen    = raw_tokens[i].len;
        uint32_t ttype   = (token_types && i < type_count) ? token_types[i] : 1u;
        uint32_t off     = (uint32_t)p_used;

        if (ttype == 3u || ttype == 4u) {
            memcpy(bpe->piece_text + p_used, s, slen);
            p_used += slen;
        } else {
            p_used += detokenize_piece(bpe, s, slen, (uint8_t*)bpe->piece_text + p_used);
        }
        bpe->piece_text[p_used++] = '\0';
        bpe->piece_off[i] = off;
        bpe->piece_len[i] = (uint32_t)(p_used - 1u - off);

        if ((slen == 13u && memcmp(s, "<|endoftext|>", 13u) == 0) ||
            (slen == 10u && memcmp(s, "<|im_end|>", 10u) == 0))
            add_eog(bpe, (uint32_t)i);
    }
    if (bpe->eos_id >= 0)
        add_eog(bpe, (uint32_t)bpe->eos_id);

    *out_bpe = bpe;
    return Q1_OK;
}

void Q1_BpeDestroy(Q1_Bpe* bpe) {
    if (!bpe)
        return;
    free(bpe->str_arena);
    free(bpe->tokens);
    free(bpe->merges);
    free(bpe->specials);
    free(bpe->piece_text);
    free(bpe->piece_off);
    free(bpe->piece_len);
    free(bpe);
}

uint32_t Q1_BpeVocabSize(const Q1_Bpe* bpe) {
    return bpe ? bpe->vocab_size : 0u;
}

int32_t Q1_BpeBosId(const Q1_Bpe* bpe) {
    return bpe ? bpe->bos_id : -1;
}

int32_t Q1_BpeEosId(const Q1_Bpe* bpe) {
    return bpe ? bpe->eos_id : -1;
}

int Q1_BpeIsEog(const Q1_Bpe* bpe, int32_t token_id) {
    if (!bpe || token_id < 0 || (uint32_t)token_id >= bpe->vocab_size)
        return 0;
    for (uint32_t i = 0; i < bpe->eog_count; i++) {
        if (bpe->eog_ids[i] == (uint32_t)token_id)
            return 1;
    }
    return 0;
}

Q1_Status Q1_BpeEncode(const Q1_Bpe* bpe, const char* text, int parse_special,
                       int32_t* out_ids, uint32_t capacity, uint32_t* out_count) {
    if (out_count)
        *out_count = 0u;
    if (!bpe || !text || !out_count || (capacity > 0 && !out_ids))
        return Q1_EINVAL;

    size_t len = strlen(text);
    EncodeOut out = { out_ids, capacity, 0u, 0 };

    if (!parse_special) {
        if (!encode_segment(bpe, (const uint8_t*)text, len, &out))
            return Q1_EINVAL;
    } else {
        size_t seg = 0, pos = 0;
        while (pos < len) {
            const SpecialToken* best = NULL;
            for (uint32_t i = 0; i < bpe->special_count; i++) {
                const SpecialToken* sp = &bpe->specials[i];
                if (sp->len <= len - pos &&
                    memcmp(text + pos, sp->text, sp->len) == 0 &&
                    (!best || sp->len > best->len))
                    best = sp;
            }
            if (best) {
                if (pos > seg && !encode_segment(bpe, (const uint8_t*)text + seg, pos - seg, &out))
                    return Q1_EINVAL;
                out_push(&out, best->id);
                pos += best->len;
                seg = pos;
            } else {
                pos++;
            }
        }
        if (len > seg && !encode_segment(bpe, (const uint8_t*)text + seg, len - seg, &out))
            return Q1_EINVAL;
    }

    *out_count = out.count;
    return out.overflow ? Q1_EINVAL : Q1_OK;
}

Q1_Status Q1_BpeDecodeToken(const Q1_Bpe* bpe, int32_t token_id,
                            const char** out_bytes, size_t* out_len) {
    if (!bpe || !out_bytes || !out_len || token_id < 0 || (uint32_t)token_id >= bpe->vocab_size)
        return Q1_EINVAL;
    *out_bytes = bpe->piece_text + bpe->piece_off[token_id];
    *out_len   = bpe->piece_len[token_id];
    return Q1_OK;
}
