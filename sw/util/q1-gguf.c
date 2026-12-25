#define _POSIX_C_SOURCE 200809L

#include "q1-gguf.h"
#include "q1-fp.h"
#include "q1-format.h"

#include <errno.h>
#include <fcntl.h>
#include <math.h>
#include <stdarg.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/stat.h>
#ifdef _WIN32
#include <io.h>
#else
#include <unistd.h>
#endif

#define GGUF_READ_BUF_BYTES 65536u

enum {
    GGUF_VAL_U8     = 0,
    GGUF_VAL_I8     = 1,
    GGUF_VAL_U16    = 2,
    GGUF_VAL_I16    = 3,
    GGUF_VAL_U32    = 4,
    GGUF_VAL_I32    = 5,
    GGUF_VAL_F32    = 6,
    GGUF_VAL_BOOL   = 7,
    GGUF_VAL_STRING = 8,
    GGUF_VAL_ARRAY  = 9,
    GGUF_VAL_U64    = 10,
    GGUF_VAL_I64    = 11,
    GGUF_VAL_F64    = 12
};

typedef enum {
    KV_KIND_UINT,
    KV_KIND_INT,
    KV_KIND_FLOAT,
    KV_KIND_STR,
    KV_KIND_STR_ARR,
    KV_KIND_U32_ARR,
    KV_KIND_OTHER
} KvKind;

typedef struct {
    char* key;
    KvKind kind;
    union {
        uint64_t u64;
        int64_t i64;
        double f64;
        char* cstr;
        struct {
            Q1_GgufStr* items;
            size_t count;
            char* arena;
        } str_arr;
        struct {
            uint32_t* items;
            size_t count;
        } u32_arr;
    } v;
} KvEntry;

struct q1_gguf {
    int fd;
    uint64_t file_size;
    uint64_t data_offset;

    KvEntry* kvs;
    size_t kv_count;

    Q1_GgufTensor* tensors;
    size_t tensor_count;
};

/* ---------------- 头部顺序缓冲流读取器（仅在 Q1_GgufOpen 期间使用） ---------------- */

typedef struct {
    int fd;
    uint64_t file_size;
    uint64_t pos;       /* 当前逻辑文件偏移 */
    uint8_t* buf;
    size_t buf_cap;
    size_t buf_pos;
    size_t buf_len;
    Q1_Status err;
} StreamReader;

static int sr_init(StreamReader* sr, int fd, uint64_t file_size) {
    memset(sr, 0, sizeof *sr);
    sr->fd        = fd;
    sr->file_size = file_size;
    sr->buf_cap   = GGUF_READ_BUF_BYTES;
    sr->buf       = malloc(sr->buf_cap);
    if (!sr->buf) {
        sr->err = Q1_ENOMEM;
        return 0;
    }
    sr->err = Q1_OK;
    return 1;
}

static void sr_destroy(StreamReader* sr) {
    free(sr->buf);
    sr->buf = NULL;
}

static int sr_refill(StreamReader* sr) {
    if (sr->err != Q1_OK)
        return 0;
    sr->buf_pos = 0;
    sr->buf_len = 0;
    for (;;) {
#ifdef _WIN32
        int n = _read(sr->fd, sr->buf, (unsigned int)sr->buf_cap);
#else
        ssize_t n = read(sr->fd, sr->buf, sr->buf_cap);
#endif
        if (n > 0) {
            sr->buf_len = (size_t)n;
            return 1;
        }
        if (n < 0 && errno == EINTR)
            continue;
        sr->err = (n == 0) ? Q1_EINVAL : Q1_EIO;
        return 0;
    }
}

static int sr_read_exact(StreamReader* sr, void* dst, size_t n) {
    if (sr->err != Q1_OK)
        return 0;
    if ((uint64_t)n > sr->file_size - sr->pos) {
        sr->err = Q1_EINVAL;
        return 0;
    }
    uint8_t* out = (uint8_t*)dst;
    size_t rem = n;
    while (rem > 0) {
        size_t avail = sr->buf_len - sr->buf_pos;
        if (avail > 0) {
            size_t take = avail < rem ? avail : rem;
            memcpy(out, sr->buf + sr->buf_pos, take);
            sr->buf_pos += take;
            sr->pos     += take;
            out         += take;
            rem         -= take;
            continue;
        }
        /* 大块读取直接从 fd 读入目标，避免多拷贝一次缓冲。 */
        if (rem >= sr->buf_cap) {
            ssize_t r = read(sr->fd, out, rem);
            if (r > 0) {
                sr->pos += (uint64_t)r;
                out     += (size_t)r;
                rem     -= (size_t)r;
                continue;
            }
            if (r < 0 && errno == EINTR)
                continue;
            sr->err = (r == 0) ? Q1_EINVAL : Q1_EIO;
            return 0;
        }
        if (!sr_refill(sr))
            return 0;
    }
    return 1;
}

static int sr_skip(StreamReader* sr, uint64_t n) {
    if (sr->err != Q1_OK)
        return 0;
    if (n > sr->file_size - sr->pos) {
        sr->err = Q1_EINVAL;
        return 0;
    }
    size_t avail = sr->buf_len - sr->buf_pos;
    if (n <= avail) {
        sr->buf_pos += (size_t)n;
        sr->pos     += n;
        return 1;
    }
    uint64_t target = sr->pos + n;
    if (lseek(sr->fd, (off_t)target, SEEK_SET) < 0) {
        sr->err = Q1_EIO;
        return 0;
    }
    sr->pos     = target;
    sr->buf_pos = 0;
    sr->buf_len = 0;
    return 1;
}

static uint8_t sr_u8(StreamReader* sr) {
    if (sr->err != Q1_OK)
        return 0;
    if (sr->buf_pos == sr->buf_len) {
        if (!sr_refill(sr))
            return 0;
    }
    sr->pos++;
    return sr->buf[sr->buf_pos++];
}

static uint16_t sr_u16(StreamReader* sr) {
    uint8_t b[2];
    if (!sr_read_exact(sr, b, sizeof b))
        return 0;
    return (uint16_t)b[0] | ((uint16_t)b[1] << 8);
}

static uint32_t sr_u32(StreamReader* sr) {
    uint8_t b[4];
    if (!sr_read_exact(sr, b, sizeof b))
        return 0;
    return (uint32_t)b[0] |
           ((uint32_t)b[1] << 8) |
           ((uint32_t)b[2] << 16) |
           ((uint32_t)b[3] << 24);
}

static uint64_t sr_u64(StreamReader* sr) {
    uint8_t b[8];
    if (!sr_read_exact(sr, b, sizeof b))
        return 0;
    return (uint64_t)b[0] |
           ((uint64_t)b[1] << 8) |
           ((uint64_t)b[2] << 16) |
           ((uint64_t)b[3] << 24) |
           ((uint64_t)b[4] << 32) |
           ((uint64_t)b[5] << 40) |
           ((uint64_t)b[6] << 48) |
           ((uint64_t)b[7] << 56);
}

static float sr_f32(StreamReader* sr) {
    uint32_t bits = sr_u32(sr);
    float v;
    memcpy(&v, &bits, sizeof v);
    return v;
}

static double sr_f64(StreamReader* sr) {
    uint64_t bits = sr_u64(sr);
    double v;
    memcpy(&v, &bits, sizeof v);
    return v;
}

static char* sr_read_cstr(StreamReader* sr) {
    uint64_t len = sr_u64(sr);
    if (sr->err != Q1_OK)
        return NULL;
    if (len > UINT32_MAX || len > sr->file_size - sr->pos || len >= SIZE_MAX) {
        sr->err = Q1_EINVAL;
        return NULL;
    }
    char* out = malloc((size_t)len + 1u);
    if (!out) {
        sr->err = Q1_ENOMEM;
        return NULL;
    }
    if (len > 0 && !sr_read_exact(sr, out, (size_t)len)) {
        free(out);
        return NULL;
    }
    out[len] = '\0';
    return out;
}

static int skip_val(StreamReader* sr, uint32_t type, unsigned depth) {
    if (sr->err != Q1_OK || depth > 4u)
        return 0;
    switch (type) {
    case GGUF_VAL_U8: case GGUF_VAL_I8: case GGUF_VAL_BOOL:
        return sr_skip(sr, 1u);
    case GGUF_VAL_U16: case GGUF_VAL_I16:
        return sr_skip(sr, 2u);
    case GGUF_VAL_U32: case GGUF_VAL_I32: case GGUF_VAL_F32:
        return sr_skip(sr, 4u);
    case GGUF_VAL_U64: case GGUF_VAL_I64: case GGUF_VAL_F64:
        return sr_skip(sr, 8u);
    case GGUF_VAL_STRING: {
        uint64_t len = sr_u64(sr);
        if (sr->err != Q1_OK)
            return 0;
        return sr_skip(sr, len);
    }
    case GGUF_VAL_ARRAY: {
        uint32_t elem = sr_u32(sr);
        uint64_t cnt  = sr_u64(sr);
        if (sr->err != Q1_OK)
            return 0;
        uint64_t elem_bytes = 0;
        switch (elem) {
        case GGUF_VAL_U8: case GGUF_VAL_I8: case GGUF_VAL_BOOL: elem_bytes = 1u; break;
        case GGUF_VAL_U16: case GGUF_VAL_I16:                   elem_bytes = 2u; break;
        case GGUF_VAL_U32: case GGUF_VAL_I32: case GGUF_VAL_F32: elem_bytes = 4u; break;
        case GGUF_VAL_U64: case GGUF_VAL_I64: case GGUF_VAL_F64: elem_bytes = 8u; break;
        default: break;
        }
        if (elem_bytes != 0) {
            if (cnt > UINT64_MAX / elem_bytes) {
                sr->err = Q1_EINVAL;
                return 0;
            }
            return sr_skip(sr, cnt * elem_bytes);
        }
        for (uint64_t i = 0; i < cnt; i++) {
            if (!skip_val(sr, elem, depth + 1u))
                return 0;
        }
        return 1;
    }
    default:
        sr->err = Q1_EINVAL;
        return 0;
    }
}

static Q1_Status parse_kv_str_array(StreamReader* sr, uint64_t cnt, KvEntry* kv) {
    if (cnt > SIZE_MAX / sizeof(Q1_GgufStr) || cnt > SIZE_MAX / sizeof(size_t))
        return Q1_EINVAL;

    Q1_GgufStr* arr = cnt ? calloc((size_t)cnt, sizeof *arr) : NULL;
    size_t* offs    = cnt ? malloc((size_t)cnt * sizeof *offs) : NULL;
    if (cnt && (!arr || !offs)) {
        free(arr);
        free(offs);
        return Q1_ENOMEM;
    }

    char* arena = NULL;
    size_t arena_len = 0;
    size_t arena_cap = 0;

    for (uint64_t i = 0; i < cnt; i++) {
        uint64_t slen = sr_u64(sr);
        if (sr->err != Q1_OK || slen > UINT32_MAX || slen > sr->file_size - sr->pos) {
            Q1_Status st = sr->err != Q1_OK ? sr->err : Q1_EINVAL;
            free(arena);
            free(offs);
            free(arr);
            return st;
        }
        if (slen > SIZE_MAX - arena_len) {
            free(arena);
            free(offs);
            free(arr);
            return Q1_EINVAL;
        }
        size_t need = arena_len + (size_t)slen;
        if (need > arena_cap) {
            size_t new_cap = arena_cap ? arena_cap : 4096u;
            while (new_cap < need) {
                if (new_cap > SIZE_MAX / 2u) {
                    new_cap = need;
                    break;
                }
                new_cap *= 2u;
            }
            char* next = realloc(arena, new_cap);
            if (!next) {
                free(arena);
                free(offs);
                free(arr);
                return Q1_ENOMEM;
            }
            arena     = next;
            arena_cap = new_cap;
        }
        if (slen > 0 && !sr_read_exact(sr, arena + arena_len, (size_t)slen)) {
            Q1_Status st = sr->err;
            free(arena);
            free(offs);
            free(arr);
            return st;
        }
        offs[i]    = arena_len;
        arr[i].len = (uint32_t)slen;
        arena_len  = need;
    }

    for (uint64_t i = 0; i < cnt; i++)
        arr[i].data = arena ? (arena + offs[i]) : "";
    free(offs);

    kv->kind            = KV_KIND_STR_ARR;
    kv->v.str_arr.items = arr;
    kv->v.str_arr.count = (size_t)cnt;
    kv->v.str_arr.arena = arena;
    return Q1_OK;
}

static Q1_Status parse_kv_entry(StreamReader* sr, KvEntry* kv) {
    kv->key = sr_read_cstr(sr);
    if (!kv->key)
        return sr->err != Q1_OK ? sr->err : Q1_ENOMEM;

    uint32_t type = sr_u32(sr);
    if (sr->err != Q1_OK)
        return sr->err;

    switch (type) {
    case GGUF_VAL_U8:   kv->kind = KV_KIND_UINT;  kv->v.u64 = sr_u8(sr); break;
    case GGUF_VAL_BOOL: kv->kind = KV_KIND_UINT;  kv->v.u64 = sr_u8(sr) ? 1u : 0u; break;
    case GGUF_VAL_U16:  kv->kind = KV_KIND_UINT;  kv->v.u64 = sr_u16(sr); break;
    case GGUF_VAL_U32:  kv->kind = KV_KIND_UINT;  kv->v.u64 = sr_u32(sr); break;
    case GGUF_VAL_U64:  kv->kind = KV_KIND_UINT;  kv->v.u64 = sr_u64(sr); break;
    case GGUF_VAL_I8:   kv->kind = KV_KIND_INT;   kv->v.i64 = (int8_t)sr_u8(sr); break;
    case GGUF_VAL_I16:  kv->kind = KV_KIND_INT;   kv->v.i64 = (int16_t)sr_u16(sr); break;
    case GGUF_VAL_I32:  kv->kind = KV_KIND_INT;   kv->v.i64 = (int32_t)sr_u32(sr); break;
    case GGUF_VAL_I64:  kv->kind = KV_KIND_INT;   kv->v.i64 = (int64_t)sr_u64(sr); break;
    case GGUF_VAL_F32:  kv->kind = KV_KIND_FLOAT; kv->v.f64 = (double)sr_f32(sr); break;
    case GGUF_VAL_F64:  kv->kind = KV_KIND_FLOAT; kv->v.f64 = sr_f64(sr); break;
    case GGUF_VAL_STRING:
        kv->kind   = KV_KIND_STR;
        kv->v.cstr = sr_read_cstr(sr);
        if (!kv->v.cstr)
            return sr->err != Q1_OK ? sr->err : Q1_ENOMEM;
        break;
    case GGUF_VAL_ARRAY: {
        uint32_t elem = sr_u32(sr);
        uint64_t cnt  = sr_u64(sr);
        if (sr->err != Q1_OK)
            return sr->err;
        if (elem == GGUF_VAL_STRING) {
            return parse_kv_str_array(sr, cnt, kv);
        } else if (elem == GGUF_VAL_U32 || elem == GGUF_VAL_I32) {
            if (cnt > SIZE_MAX / sizeof(uint32_t))
                return Q1_EINVAL;
            uint32_t* arr = cnt ? malloc((size_t)cnt * sizeof *arr) : NULL;
            if (cnt && !arr)
                return Q1_ENOMEM;
            for (uint64_t i = 0; i < cnt; i++)
                arr[i] = sr_u32(sr);
            if (sr->err != Q1_OK) {
                free(arr);
                return sr->err;
            }
            kv->kind            = KV_KIND_U32_ARR;
            kv->v.u32_arr.items = arr;
            kv->v.u32_arr.count = (size_t)cnt;
        } else {
            kv->kind = KV_KIND_OTHER;
            uint64_t elem_bytes = 0;
            switch (elem) {
            case GGUF_VAL_U8: case GGUF_VAL_I8: case GGUF_VAL_BOOL: elem_bytes = 1u; break;
            case GGUF_VAL_U16: case GGUF_VAL_I16:                   elem_bytes = 2u; break;
            case GGUF_VAL_F32:                                       elem_bytes = 4u; break;
            case GGUF_VAL_U64: case GGUF_VAL_I64: case GGUF_VAL_F64: elem_bytes = 8u; break;
            default: break;
            }
            if (elem_bytes != 0) {
                if (cnt > UINT64_MAX / elem_bytes || !sr_skip(sr, cnt * elem_bytes))
                    return sr->err != Q1_OK ? sr->err : Q1_EINVAL;
            } else {
                for (uint64_t i = 0; i < cnt; i++) {
                    if (!skip_val(sr, elem, 1u))
                        return sr->err != Q1_OK ? sr->err : Q1_EINVAL;
                }
            }
        }
        break;
    }
    default:
        return Q1_EINVAL;
    }

    return sr->err;
}

static Q1_Status calc_tensor_bytes(const Q1_GgufTensor* t, size_t* out_bytes) {
    return Q1_FormatTensorBytes(t->type, t->dims, t->rank, out_bytes);
}

static const KvEntry* find_kv(const Q1_Gguf* g, const char* key) {
    if (!g || !key)
        return NULL;
    for (size_t i = 0; i < g->kv_count; i++) {
        if (g->kvs[i].key && strcmp(g->kvs[i].key, key) == 0)
            return &g->kvs[i];
    }
    return NULL;
}

Q1_Status Q1_GgufOpen(const char* path, Q1_Gguf** out_gguf) {
    if (!out_gguf)
        return Q1_EINVAL;
    *out_gguf = NULL;
    if (!path)
        return Q1_EINVAL;

#ifdef _WIN32
    int fd = _open(path, _O_RDONLY | _O_BINARY);
    if (fd < 0)
        return Q1_EIO;

    struct __stat64 st;
    if (_fstat64(fd, &st) != 0 || st.st_size <= 24) {
        _close(fd);
        return Q1_EIO;
    }
#else
    int fd = open(path, O_RDONLY);
    if (fd < 0)
        return Q1_EIO;

    struct stat st;
    if (fstat(fd, &st) != 0 || st.st_size <= 24) {
        close(fd);
        return Q1_EIO;
    }
#endif
    uint64_t file_size = (uint64_t)st.st_size;

    Q1_Gguf* g = calloc(1, sizeof *g);
    if (!g) {
#ifdef _WIN32
        _close(fd);
#else
        close(fd);
#endif
        return Q1_ENOMEM;
    }
    g->fd        = fd;
    g->file_size = file_size;

    StreamReader sr;
    if (!sr_init(&sr, fd, file_size)) {
        Q1_GgufClose(g);
        return Q1_ENOMEM;
    }

    char magic[4];
    if (!sr_read_exact(&sr, magic, 4u) || memcmp(magic, "GGUF", 4u) != 0) {
        Q1_Status err = sr.err != Q1_OK ? sr.err : Q1_EINVAL;
        sr_destroy(&sr);
        Q1_GgufClose(g);
        return err;
    }

    uint32_t version  = sr_u32(&sr);
    uint64_t n_tensor = sr_u64(&sr);
    uint64_t n_kv     = sr_u64(&sr);
    if (sr.err != Q1_OK || version != 3u || n_kv > 65536u || n_tensor > 1048576u) {
        Q1_Status err = sr.err != Q1_OK ? sr.err : Q1_EINVAL;
        sr_destroy(&sr);
        Q1_GgufClose(g);
        return err;
    }

    if (n_kv > 0) {
        g->kvs = calloc((size_t)n_kv, sizeof *g->kvs);
        if (!g->kvs) {
            sr_destroy(&sr);
            Q1_GgufClose(g);
            return Q1_ENOMEM;
        }
        g->kv_count = (size_t)n_kv;
        for (size_t i = 0; i < g->kv_count; i++) {
            Q1_Status kst = parse_kv_entry(&sr, &g->kvs[i]);
            if (kst != Q1_OK) {
                sr_destroy(&sr);
                Q1_GgufClose(g);
                return kst;
            }
        }
    }

    uint32_t align = 32u;
    if (Q1_GgufHasKey(g, "general.alignment")) {
        if (Q1_GgufGetU32(g, "general.alignment", &align) != Q1_OK ||
            align == 0 || (align & (align - 1u)) != 0 || align > 4096u) {
            sr_destroy(&sr);
            Q1_GgufClose(g);
            return Q1_EINVAL;
        }
    }

    uint64_t* raw_offsets = NULL;
    if (n_tensor > 0) {
        g->tensors  = calloc((size_t)n_tensor, sizeof *g->tensors);
        raw_offsets = malloc((size_t)n_tensor * sizeof *raw_offsets);
        if (!g->tensors || !raw_offsets) {
            free(raw_offsets);
            sr_destroy(&sr);
            Q1_GgufClose(g);
            return Q1_ENOMEM;
        }
        g->tensor_count = (size_t)n_tensor;

        for (size_t i = 0; i < g->tensor_count; i++) {
            Q1_GgufTensor* t = &g->tensors[i];
            t->name = sr_read_cstr(&sr);
            if (!t->name) {
                Q1_Status err = sr.err != Q1_OK ? sr.err : Q1_ENOMEM;
                free(raw_offsets);
                sr_destroy(&sr);
                Q1_GgufClose(g);
                return err;
            }
            t->rank = sr_u32(&sr);
            if (sr.err != Q1_OK || t->rank == 0 || t->rank > Q1_GGUF_MAX_DIMS) {
                Q1_Status err = sr.err != Q1_OK ? sr.err : Q1_EINVAL;
                free(raw_offsets);
                sr_destroy(&sr);
                Q1_GgufClose(g);
                return err;
            }
            for (uint32_t d = 0; d < t->rank; d++)
                t->dims[d] = sr_u64(&sr);
            t->type        = sr_u32(&sr);
            raw_offsets[i] = sr_u64(&sr);
            if (sr.err != Q1_OK) {
                Q1_Status err = sr.err;
                free(raw_offsets);
                sr_destroy(&sr);
                Q1_GgufClose(g);
                return err;
            }
        }
    }

    uint64_t header_end = sr.pos;
    sr_destroy(&sr);

    uint64_t align_mask = (uint64_t)align - 1u;
    if (header_end > UINT64_MAX - align_mask) {
        free(raw_offsets);
        Q1_GgufClose(g);
        return Q1_EINVAL;
    }
    g->data_offset = (header_end + align_mask) & ~align_mask;
    if (g->data_offset > file_size) {
        free(raw_offsets);
        Q1_GgufClose(g);
        return Q1_EINVAL;
    }

    uint64_t data_avail = file_size - g->data_offset;
    for (size_t i = 0; i < g->tensor_count; i++) {
        Q1_GgufTensor* t = &g->tensors[i];
        Q1_Status tst = calc_tensor_bytes(t, &t->bytes);
        if (tst == Q1_ENOTSUP) {
            /* 未注册张量类型允许打开 GGUF，推迟到模型包校验或读取时 Fail-Fast。 */
            if (raw_offsets[i] > data_avail) {
                free(raw_offsets);
                Q1_GgufClose(g);
                return Q1_EINVAL;
            }
            t->bytes  = 0u;
            t->offset = g->data_offset + raw_offsets[i];
            continue;
        }
        if (tst != Q1_OK) {
            free(raw_offsets);
            Q1_GgufClose(g);
            return tst;
        }
        if (raw_offsets[i] > data_avail || (uint64_t)t->bytes > data_avail - raw_offsets[i]) {
            free(raw_offsets);
            Q1_GgufClose(g);
            return Q1_EINVAL;
        }
        t->offset = g->data_offset + raw_offsets[i];
    }
    free(raw_offsets);

    *out_gguf = g;
    return Q1_OK;
}

void Q1_GgufClose(Q1_Gguf* gguf) {
    if (!gguf)
        return;
    for (size_t i = 0; i < gguf->kv_count; i++) {
        free(gguf->kvs[i].key);
        if (gguf->kvs[i].kind == KV_KIND_STR) {
            free(gguf->kvs[i].v.cstr);
        } else if (gguf->kvs[i].kind == KV_KIND_STR_ARR) {
            free(gguf->kvs[i].v.str_arr.items);
            free(gguf->kvs[i].v.str_arr.arena);
        } else if (gguf->kvs[i].kind == KV_KIND_U32_ARR) {
            free(gguf->kvs[i].v.u32_arr.items);
        }
    }
    free(gguf->kvs);
    for (size_t i = 0; i < gguf->tensor_count; i++)
        free((void*)gguf->tensors[i].name);
    free(gguf->tensors);
    if (gguf->fd >= 0) {
#ifdef _WIN32
        _close(gguf->fd);
#else
        close(gguf->fd);
#endif
    }
    free(gguf);
}

int Q1_GgufHasKey(const Q1_Gguf* gguf, const char* key) {
    return find_kv(gguf, key) != NULL;
}

Q1_Status Q1_GgufGetU64(const Q1_Gguf* gguf, const char* key, uint64_t* out_val) {
    if (!out_val)
        return Q1_EINVAL;
    const KvEntry* kv = find_kv(gguf, key);
    if (!kv)
        return Q1_EINVAL;
    if (kv->kind == KV_KIND_UINT) {
        *out_val = kv->v.u64;
        return Q1_OK;
    }
    if (kv->kind == KV_KIND_INT && kv->v.i64 >= 0) {
        *out_val = (uint64_t)kv->v.i64;
        return Q1_OK;
    }
    return Q1_EINVAL;
}

Q1_Status Q1_GgufGetU32(const Q1_Gguf* gguf, const char* key, uint32_t* out_val) {
    if (!out_val)
        return Q1_EINVAL;
    uint64_t v = 0;
    Q1_Status st = Q1_GgufGetU64(gguf, key, &v);
    if (st != Q1_OK || v > UINT32_MAX)
        return Q1_EINVAL;
    *out_val = (uint32_t)v;
    return Q1_OK;
}

Q1_Status Q1_GgufGetF32(const Q1_Gguf* gguf, const char* key, float* out_val) {
    if (!out_val)
        return Q1_EINVAL;
    const KvEntry* kv = find_kv(gguf, key);
    if (!kv || kv->kind != KV_KIND_FLOAT)
        return Q1_EINVAL;
    float v = (float)kv->v.f64;
    if (!isfinite(v))
        return Q1_EINVAL;
    *out_val = v;
    return Q1_OK;
}

Q1_Status Q1_GgufGetStr(const Q1_Gguf* gguf, const char* key, const char** out_cstr) {
    if (!out_cstr)
        return Q1_EINVAL;
    const KvEntry* kv = find_kv(gguf, key);
    if (!kv || kv->kind != KV_KIND_STR)
        return Q1_EINVAL;
    *out_cstr = kv->v.cstr;
    return Q1_OK;
}

Q1_Status Q1_GgufGetStrArray(const Q1_Gguf* gguf, const char* key,
                             const Q1_GgufStr** out_items, size_t* out_count) {
    if (!out_items || !out_count)
        return Q1_EINVAL;
    const KvEntry* kv = find_kv(gguf, key);
    if (!kv || kv->kind != KV_KIND_STR_ARR)
        return Q1_EINVAL;
    *out_items = kv->v.str_arr.items;
    *out_count = kv->v.str_arr.count;
    return Q1_OK;
}

Q1_Status Q1_GgufGetU32Array(const Q1_Gguf* gguf, const char* key,
                             const uint32_t** out_items, size_t* out_count) {
    if (!out_items || !out_count)
        return Q1_EINVAL;
    const KvEntry* kv = find_kv(gguf, key);
    if (!kv || kv->kind != KV_KIND_U32_ARR)
        return Q1_EINVAL;
    *out_items = kv->v.u32_arr.items;
    *out_count = kv->v.u32_arr.count;
    return Q1_OK;
}

size_t Q1_GgufTensorCount(const Q1_Gguf* gguf) {
    return gguf ? gguf->tensor_count : 0u;
}

const Q1_GgufTensor* Q1_GgufTensorAt(const Q1_Gguf* gguf, size_t index) {
    if (!gguf || index >= gguf->tensor_count)
        return NULL;
    return &gguf->tensors[index];
}

const Q1_GgufTensor* Q1_GgufFindTensor(const Q1_Gguf* gguf, const char* name) {
    if (!gguf || !name)
        return NULL;
    for (size_t i = 0; i < gguf->tensor_count; i++) {
        if (gguf->tensors[i].name && strcmp(gguf->tensors[i].name, name) == 0)
            return &gguf->tensors[i];
    }
    return NULL;
}

Q1_Status Q1_GgufReadTensorRange(const Q1_Gguf* gguf, const Q1_GgufTensor* tensor,
                                 uint64_t byte_offset, void* dst, size_t bytes) {
    if (!gguf || gguf->fd < 0 || !tensor)
        return Q1_EINVAL;
    if (tensor->bytes == 0u)
        return Q1_ENOTSUP;
    if (byte_offset > (uint64_t)tensor->bytes ||
        (uint64_t)bytes > (uint64_t)tensor->bytes - byte_offset)
        return Q1_EINVAL;
    if (bytes == 0)
        return Q1_OK;
    if (!dst)
        return Q1_EINVAL;

    uint8_t* out = (uint8_t*)dst;
    uint64_t file_off = tensor->offset + byte_offset;
    size_t done = 0;
#ifdef _WIN32
    if (_lseeki64(gguf->fd, (__int64)file_off, SEEK_SET) < 0)
        return Q1_EIO;
    while (done < bytes) {
        size_t rem = bytes - done;
        unsigned int chunk = rem > 0x40000000u ? 0x40000000u : (unsigned int)rem;
        int n = _read(gguf->fd, out + done, chunk);
        if (n > 0) {
            done += (size_t)n;
            continue;
        }
        if (n < 0 && errno == EINTR)
            continue;
        return Q1_EIO;
    }
#else
    while (done < bytes) {
        ssize_t n = pread(gguf->fd, out + done, bytes - done, (off_t)(file_off + done));
        if (n > 0) {
            done += (size_t)n;
            continue;
        }
        if (n < 0 && errno == EINTR)
            continue;
        return Q1_EIO;
    }
#endif
    return Q1_OK;
}

Q1_Status Q1_GgufReadTensor(const Q1_Gguf* gguf, const Q1_GgufTensor* tensor,
                            void* dst, size_t buf_bytes) {
    if (!tensor)
        return Q1_EINVAL;
    if (tensor->bytes == 0u)
        return Q1_ENOTSUP;
    if (buf_bytes < tensor->bytes)
        return Q1_EINVAL;
    return Q1_GgufReadTensorRange(gguf, tensor, 0u, dst, tensor->bytes);
}

Q1_Status Q1_GgufReadF32Tensor(const Q1_Gguf* gguf, float** out_values,
                               size_t expected_elems, const char* name_fmt, ...) {
    if (out_values)
        *out_values = NULL;
    if (!gguf || !out_values || !name_fmt || expected_elems == 0)
        return Q1_EINVAL;

    char buf[128];
    va_list ap;
    va_start(ap, name_fmt);
    int n = vsnprintf(buf, sizeof buf, name_fmt, ap);
    va_end(ap);
    if (n < 0 || (size_t)n >= sizeof buf)
        return Q1_EINVAL;

    const Q1_GgufTensor* t = Q1_GgufFindTensor(gguf, buf);
    if (!t)
        return Q1_EINVAL;

    uint64_t count = 1;
    for (uint32_t d = 0; d < t->rank; d++)
        count *= t->dims[d];
    if (count != expected_elems || expected_elems > SIZE_MAX / sizeof(float))
        return Q1_EINVAL;

    float* dst = malloc(expected_elems * sizeof(float));
    if (!dst)
        return Q1_ENOMEM;

    if (t->type == Q1_GGUF_TYPE_F32) {
        Q1_Status st = Q1_GgufReadTensor(gguf, t, dst, expected_elems * sizeof(float));
        if (st != Q1_OK) {
            free(dst);
            return st;
        }
    } else if (t->type == Q1_GGUF_TYPE_F16 || t->type == Q1_GGUF_TYPE_BF16) {
        /* 将 16-bit 原始数据直接读入 dst 后半区并原地前向展开，零额外堆分配。 */
        uint8_t* p = (uint8_t*)dst + expected_elems * 2u;
        Q1_Status st = Q1_GgufReadTensor(gguf, t, p, expected_elems * 2u);
        if (st != Q1_OK) {
            free(dst);
            return st;
        }
        if (t->type == Q1_GGUF_TYPE_F16) {
            for (size_t i = 0; i < expected_elems; i++) {
                uint16_t raw = (uint16_t)p[i * 2u] | ((uint16_t)p[i * 2u + 1u] << 8);
                dst[i] = q1_fp16_to_f32(raw);
            }
        } else {
            for (size_t i = 0; i < expected_elems; i++) {
                uint16_t raw = (uint16_t)p[i * 2u] | ((uint16_t)p[i * 2u + 1u] << 8);
                dst[i] = q1_bf16_to_f32(raw);
            }
        }
    } else {
        free(dst);
        return Q1_ENOTSUP;
    }

    *out_values = dst;
    return Q1_OK;
}
