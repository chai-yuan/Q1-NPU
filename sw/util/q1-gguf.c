#define _POSIX_C_SOURCE 200809L

#include "q1-gguf.h"
#include "../accel/q1-accel-internal.h"

#include <fcntl.h>
#include <math.h>
#include <stdarg.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <unistd.h>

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
        } str_arr;
        struct {
            uint32_t* items;
            size_t count;
        } u32_arr;
    } v;
} KvEntry;

struct q1_gguf {
    uint8_t* mapping;
    size_t mapping_bytes;
    size_t data_offset;

    KvEntry* kvs;
    size_t kv_count;

    Q1_GgufTensor* tensors;
    size_t tensor_count;
};

typedef struct {
    const uint8_t* p;
    const uint8_t* end;
    int ok;
} Cursor;

static uint8_t cur_u8(Cursor* c) {
    if (!c->ok || c->p >= c->end) {
        c->ok = 0;
        return 0;
    }
    return *c->p++;
}

static uint16_t cur_u16(Cursor* c) {
    uint16_t lo = cur_u8(c);
    return (uint16_t)(lo | ((uint16_t)cur_u8(c) << 8));
}

static uint32_t cur_u32(Cursor* c) {
    uint32_t lo = cur_u16(c);
    return lo | ((uint32_t)cur_u16(c) << 16);
}

static uint64_t cur_u64(Cursor* c) {
    uint64_t lo = cur_u32(c);
    return lo | ((uint64_t)cur_u32(c) << 32);
}

static float cur_f32(Cursor* c) {
    uint32_t bits = cur_u32(c);
    float v;
    memcpy(&v, &bits, sizeof v);
    return v;
}

static double cur_f64(Cursor* c) {
    uint64_t bits = cur_u64(c);
    double v;
    memcpy(&v, &bits, sizeof v);
    return v;
}

static Q1_GgufStr cur_raw_str(Cursor* c) {
    Q1_GgufStr s = { NULL, 0 };
    uint64_t len = cur_u64(c);
    if (!c->ok || len > UINT32_MAX || len > (uint64_t)(c->end - c->p)) {
        c->ok = 0;
        return s;
    }
    s.data = (const char*)c->p;
    s.len  = (uint32_t)len;
    c->p  += (size_t)len;
    return s;
}

static char* dup_raw_str(const Q1_GgufStr* s) {
    char* out = malloc((size_t)s->len + 1u);
    if (!out)
        return NULL;
    if (s->len)
        memcpy(out, s->data, s->len);
    out[s->len] = '\0';
    return out;
}

static int skip_val(Cursor* c, uint32_t type, unsigned depth) {
    if (!c->ok || depth > 4u)
        return 0;
    switch (type) {
    case GGUF_VAL_U8: case GGUF_VAL_I8: case GGUF_VAL_BOOL:
        (void)cur_u8(c); return c->ok;
    case GGUF_VAL_U16: case GGUF_VAL_I16:
        (void)cur_u16(c); return c->ok;
    case GGUF_VAL_U32: case GGUF_VAL_I32: case GGUF_VAL_F32:
        (void)cur_u32(c); return c->ok;
    case GGUF_VAL_U64: case GGUF_VAL_I64: case GGUF_VAL_F64:
        (void)cur_u64(c); return c->ok;
    case GGUF_VAL_STRING:
        (void)cur_raw_str(c); return c->ok;
    case GGUF_VAL_ARRAY: {
        uint32_t elem = cur_u32(c);
        uint64_t cnt  = cur_u64(c);
        if (!c->ok)
            return 0;
        for (uint64_t i = 0; i < cnt; i++) {
            if (!skip_val(c, elem, depth + 1u))
                return 0;
        }
        return 1;
    }
    default:
        c->ok = 0;
        return 0;
    }
}

static Q1_Status parse_kv_entry(Cursor* c, KvEntry* kv) {
    Q1_GgufStr kstr = cur_raw_str(c);
    uint32_t type   = cur_u32(c);
    if (!c->ok)
        return Q1_EINVAL;

    kv->key = dup_raw_str(&kstr);
    if (!kv->key)
        return Q1_ENOMEM;

    switch (type) {
    case GGUF_VAL_U8:   kv->kind = KV_KIND_UINT;  kv->v.u64 = cur_u8(c); break;
    case GGUF_VAL_BOOL: kv->kind = KV_KIND_UINT;  kv->v.u64 = cur_u8(c) ? 1u : 0u; break;
    case GGUF_VAL_U16:  kv->kind = KV_KIND_UINT;  kv->v.u64 = cur_u16(c); break;
    case GGUF_VAL_U32:  kv->kind = KV_KIND_UINT;  kv->v.u64 = cur_u32(c); break;
    case GGUF_VAL_U64:  kv->kind = KV_KIND_UINT;  kv->v.u64 = cur_u64(c); break;
    case GGUF_VAL_I8:   kv->kind = KV_KIND_INT;   kv->v.i64 = (int8_t)cur_u8(c); break;
    case GGUF_VAL_I16:  kv->kind = KV_KIND_INT;   kv->v.i64 = (int16_t)cur_u16(c); break;
    case GGUF_VAL_I32:  kv->kind = KV_KIND_INT;   kv->v.i64 = (int32_t)cur_u32(c); break;
    case GGUF_VAL_I64:  kv->kind = KV_KIND_INT;   kv->v.i64 = (int64_t)cur_u64(c); break;
    case GGUF_VAL_F32:  kv->kind = KV_KIND_FLOAT; kv->v.f64 = (double)cur_f32(c); break;
    case GGUF_VAL_F64:  kv->kind = KV_KIND_FLOAT; kv->v.f64 = cur_f64(c); break;
    case GGUF_VAL_STRING: {
        Q1_GgufStr s = cur_raw_str(c);
        if (!c->ok)
            return Q1_EINVAL;
        kv->kind   = KV_KIND_STR;
        kv->v.cstr = dup_raw_str(&s);
        if (!kv->v.cstr)
            return Q1_ENOMEM;
        break;
    }
    case GGUF_VAL_ARRAY: {
        uint32_t elem = cur_u32(c);
        uint64_t cnt  = cur_u64(c);
        if (!c->ok)
            return Q1_EINVAL;
        if (elem == GGUF_VAL_STRING) {
            if (cnt > SIZE_MAX / sizeof(Q1_GgufStr))
                return Q1_EINVAL;
            Q1_GgufStr* arr = cnt ? calloc((size_t)cnt, sizeof *arr) : NULL;
            if (cnt && !arr)
                return Q1_ENOMEM;
            for (uint64_t i = 0; i < cnt; i++) {
                arr[i] = cur_raw_str(c);
                if (!c->ok) {
                    free(arr);
                    return Q1_EINVAL;
                }
            }
            kv->kind = KV_KIND_STR_ARR;
            kv->v.str_arr.items = arr;
            kv->v.str_arr.count = (size_t)cnt;
        } else if (elem == GGUF_VAL_U32 || elem == GGUF_VAL_I32) {
            if (cnt > SIZE_MAX / sizeof(uint32_t))
                return Q1_EINVAL;
            uint32_t* arr = cnt ? malloc((size_t)cnt * sizeof *arr) : NULL;
            if (cnt && !arr)
                return Q1_ENOMEM;
            for (uint64_t i = 0; i < cnt; i++)
                arr[i] = cur_u32(c);
            if (!c->ok) {
                free(arr);
                return Q1_EINVAL;
            }
            kv->kind = KV_KIND_U32_ARR;
            kv->v.u32_arr.items = arr;
            kv->v.u32_arr.count = (size_t)cnt;
        } else {
            kv->kind = KV_KIND_OTHER;
            for (uint64_t i = 0; i < cnt; i++) {
                if (!skip_val(c, elem, 1u))
                    return Q1_EINVAL;
            }
        }
        break;
    }
    default:
        return Q1_EINVAL;
    }

    return c->ok ? Q1_OK : Q1_EINVAL;
}

static Q1_Status calc_tensor_bytes(const Q1_GgufTensor* t, size_t* out_bytes) {
    uint64_t elems = 1;
    for (uint32_t d = 0; d < t->rank; d++) {
        if (t->dims[d] == 0 || elems > UINT64_MAX / t->dims[d])
            return Q1_EINVAL;
        elems *= t->dims[d];
    }

    uint64_t bytes = 0;
    switch (t->type) {
    case Q1_GGUF_TYPE_F32:
        if (elems > UINT64_MAX / 4u) return Q1_EINVAL;
        bytes = elems * 4u;
        break;
    case Q1_GGUF_TYPE_F16:
    case Q1_GGUF_TYPE_BF16:
        if (elems > UINT64_MAX / 2u) return Q1_EINVAL;
        bytes = elems * 2u;
        break;
    case Q1_GGUF_TYPE_Q1_0:
        if (t->dims[0] % 128u != 0 || elems % 128u != 0)
            return Q1_EINVAL;
        if ((elems / 128u) > UINT64_MAX / 18u)
            return Q1_EINVAL;
        bytes = (elems / 128u) * 18u;
        break;
    default:
        return Q1_ENOTSUP;
    }

    if (bytes > SIZE_MAX)
        return Q1_EINVAL;
    *out_bytes = (size_t)bytes;
    return Q1_OK;
}

static const KvEntry* find_kv(const Q1_Gguf* g, const char* key) {
    if (!g || !key)
        return NULL;
    for (size_t i = 0; i < g->kv_count; i++) {
        if (strcmp(g->kvs[i].key, key) == 0)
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

    int fd = open(path, O_RDONLY);
    if (fd < 0)
        return Q1_EIO;

    struct stat st;
    if (fstat(fd, &st) != 0 || st.st_size <= 24) {
        close(fd);
        return Q1_EIO;
    }
    size_t file_size = (size_t)st.st_size;
    uint8_t* mapping = mmap(NULL, file_size, PROT_READ, MAP_PRIVATE, fd, 0);
    close(fd);
    if (mapping == MAP_FAILED)
        return Q1_EIO;

    Q1_Gguf* g = calloc(1, sizeof *g);
    if (!g) {
        munmap(mapping, file_size);
        return Q1_ENOMEM;
    }
    g->mapping       = mapping;
    g->mapping_bytes = file_size;

    Cursor c = { mapping, mapping + file_size, 1 };
    if (memcmp(c.p, "GGUF", 4) != 0) {
        Q1_GgufClose(g);
        return Q1_EINVAL;
    }
    c.p += 4;
    uint32_t version  = cur_u32(&c);
    uint64_t n_tensor = cur_u64(&c);
    uint64_t n_kv     = cur_u64(&c);
    if (!c.ok || version != 3u || n_kv > 65536u || n_tensor > 1048576u) {
        Q1_GgufClose(g);
        return Q1_EINVAL;
    }

    if (n_kv > 0) {
        g->kvs = calloc((size_t)n_kv, sizeof *g->kvs);
        if (!g->kvs) {
            Q1_GgufClose(g);
            return Q1_ENOMEM;
        }
        g->kv_count = (size_t)n_kv;
        for (size_t i = 0; i < g->kv_count; i++) {
            Q1_Status kst = parse_kv_entry(&c, &g->kvs[i]);
            if (kst != Q1_OK) {
                Q1_GgufClose(g);
                return kst;
            }
        }
    }

    uint32_t align = 32u;
    if (Q1_GgufHasKey(g, "general.alignment")) {
        if (Q1_GgufGetU32(g, "general.alignment", &align) != Q1_OK ||
            align == 0 || (align & (align - 1u)) != 0 || align > 4096u) {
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
            Q1_GgufClose(g);
            return Q1_ENOMEM;
        }
        g->tensor_count = (size_t)n_tensor;

        for (size_t i = 0; i < g->tensor_count; i++) {
            Q1_GgufTensor* t = &g->tensors[i];
            Q1_GgufStr tname = cur_raw_str(&c);
            t->rank = cur_u32(&c);
            if (!c.ok || t->rank == 0 || t->rank > Q1_GGUF_MAX_DIMS) {
                free(raw_offsets);
                Q1_GgufClose(g);
                return Q1_EINVAL;
            }
            for (uint32_t d = 0; d < t->rank; d++)
                t->dims[d] = cur_u64(&c);
            t->type = cur_u32(&c);
            raw_offsets[i] = cur_u64(&c);
            if (!c.ok) {
                free(raw_offsets);
                Q1_GgufClose(g);
                return Q1_EINVAL;
            }
            t->name = dup_raw_str(&tname);
            if (!t->name) {
                free(raw_offsets);
                Q1_GgufClose(g);
                return Q1_ENOMEM;
            }
        }
    }

    size_t header_end = (size_t)(c.p - mapping);
    g->data_offset = Q1_ALIGN_UP(header_end, align);
    if (g->data_offset > file_size) {
        free(raw_offsets);
        Q1_GgufClose(g);
        return Q1_EINVAL;
    }

    size_t data_avail = file_size - g->data_offset;
    for (size_t i = 0; i < g->tensor_count; i++) {
        Q1_GgufTensor* t = &g->tensors[i];
        Q1_Status tst = calc_tensor_bytes(t, &t->bytes);
        if (tst != Q1_OK) {
            free(raw_offsets);
            Q1_GgufClose(g);
            return tst;
        }
        if (raw_offsets[i] > data_avail || t->bytes > data_avail - (size_t)raw_offsets[i]) {
            free(raw_offsets);
            Q1_GgufClose(g);
            return Q1_EINVAL;
        }
        t->data = mapping + g->data_offset + (size_t)raw_offsets[i];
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
        if (gguf->kvs[i].kind == KV_KIND_STR)
            free(gguf->kvs[i].v.cstr);
        else if (gguf->kvs[i].kind == KV_KIND_STR_ARR)
            free(gguf->kvs[i].v.str_arr.items);
        else if (gguf->kvs[i].kind == KV_KIND_U32_ARR)
            free(gguf->kvs[i].v.u32_arr.items);
    }
    free(gguf->kvs);
    for (size_t i = 0; i < gguf->tensor_count; i++)
        free((void*)gguf->tensors[i].name);
    free(gguf->tensors);
    if (gguf->mapping)
        munmap(gguf->mapping, gguf->mapping_bytes);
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

const Q1_GgufTensor* Q1_GgufFindTensor(const Q1_Gguf* gguf, const char* name) {
    if (!gguf || !name)
        return NULL;
    for (size_t i = 0; i < gguf->tensor_count; i++) {
        if (strcmp(gguf->tensors[i].name, name) == 0)
            return &gguf->tensors[i];
    }
    return NULL;
}

const Q1_GgufTensor* Q1_GgufFindTensorFmt(const Q1_Gguf* gguf, const char* fmt, ...) {
    if (!gguf || !fmt)
        return NULL;
    char buf[128];
    va_list ap;
    va_start(ap, fmt);
    int n = vsnprintf(buf, sizeof buf, fmt, ap);
    va_end(ap);
    if (n < 0 || (size_t)n >= sizeof buf)
        return NULL;
    return Q1_GgufFindTensor(gguf, buf);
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
        memcpy(dst, t->data, expected_elems * sizeof(float));
    } else if (t->type == Q1_GGUF_TYPE_F16) {
        const uint8_t* p = (const uint8_t*)t->data;
        for (size_t i = 0; i < expected_elems; i++) {
            uint16_t raw = (uint16_t)p[i * 2u] | ((uint16_t)p[i * 2u + 1u] << 8);
            dst[i] = q1_fp16_to_f32(raw);
        }
    } else if (t->type == Q1_GGUF_TYPE_BF16) {
        const uint8_t* p = (const uint8_t*)t->data;
        for (size_t i = 0; i < expected_elems; i++) {
            uint16_t raw = (uint16_t)p[i * 2u] | ((uint16_t)p[i * 2u + 1u] << 8);
            dst[i] = q1_bf16_to_f32(raw);
        }
    } else {
        free(dst);
        return Q1_ENOTSUP;
    }

    *out_values = dst;
    return Q1_OK;
}
