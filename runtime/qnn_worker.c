#define _POSIX_C_SOURCE 200809L
#include <stdint.h>
#include <stdbool.h>
#include <assert.h>
#include <stddef.h>
#include <stdlib.h>
#include <stdio.h>
#include <string.h>
#include <math.h>
#include <time.h>
#include <fcntl.h>
#include <unistd.h>
#include <sys/mman.h>
#include <sys/stat.h>

#include "QNN/QnnInterface.h"
#include "QNN/System/QnnSystemInterface.h"
#include "QNN/HTP/QnnHtpDevice.h"
#include "QNN/HTP/QnnHtpPerfInfrastructure.h"
#include "QNN/HTP/QnnHtpMem.h"
#include "QNN/HTP/QnnHtpContext.h"
#include <arm_neon.h>

extern void *dlopen(const char *, int);
extern void *dlsym(void *, const char *);
extern char *dlerror(void);
extern void __libc_init(void *raw_args, void (*onexit)(void),
                        int (*slingshot)(int, char **, char **), void *structors);

#define RTLD_NOW 2
#define MAX_MODELS 8
#define MAX_TENSORS 64

static double now_ms(void) {
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return ts.tv_sec * 1000.0 + ts.tv_nsec / 1e6;
}

static inline uint16_t f32_to_f16(float f) {
    __fp16 h = (__fp16)f;
    uint16_t u;
    memcpy(&u, &h, 2);
    return u;
}

static inline float f16_to_f32(uint16_t u) {
    __fp16 h;
    memcpy(&h, &u, 2);
    return (float)h;
}

typedef void *(*rpcmem_alloc_fn)(int heapid, uint32_t flags, int size);
typedef void (*rpcmem_free_fn)(void *po);
typedef int (*rpcmem_to_fd_fn)(void *po);
static rpcmem_alloc_fn g_rpcmem_alloc = NULL;
static rpcmem_free_fn g_rpcmem_free = NULL;
static rpcmem_to_fd_fn g_rpcmem_to_fd = NULL;
static int g_rpcmem_ready = 0;

static void init_rpcmem(void) {
    void *lib = dlopen("libcdsprpc.so", RTLD_NOW);
    if (!lib) lib = dlopen("/vendor/lib64/libcdsprpc.so", RTLD_NOW);
    if (!lib) {
        fprintf(stderr, "RPCMEM: dlopen(libcdsprpc.so) failed: %s\n", dlerror());
        return;
    }
    g_rpcmem_alloc = (rpcmem_alloc_fn)dlsym(lib, "rpcmem_alloc");
    g_rpcmem_free = (rpcmem_free_fn)dlsym(lib, "rpcmem_free");
    g_rpcmem_to_fd = (rpcmem_to_fd_fn)dlsym(lib, "rpcmem_to_fd");
    if (g_rpcmem_alloc && g_rpcmem_free && g_rpcmem_to_fd) {
        g_rpcmem_ready = 1;
        fprintf(stderr, "RPCMEM: libcdsprpc.so loaded successfully\n");
    }
}

typedef struct {
    Qnn_Tensor_t tensor;
    size_t num_elems;
    size_t byte_size;
    Qnn_DataType_t dtype;
    float scale;
    int32_t offset;
    void *buf;
    size_t shm_off;
    uint32_t rank;
    uint32_t dims[8];
    Qnn_MemHandle_t mem_handle;
    int is_rpcmem;
    void *ion_buf;
    char name[128];
} TensorBuf;

typedef struct {
    Qnn_ContextHandle_t ctx;
    int owns_ctx;
    Qnn_GraphHandle_t graph;
    char graph_name[128];
    uint32_t num_in;
    uint32_t num_out;
    TensorBuf ins[MAX_TENSORS];
    TensorBuf outs[MAX_TENSORS];
    Qnn_Tensor_t q_ins[MAX_TENSORS];
    Qnn_Tensor_t q_outs[MAX_TENSORS];
    void *rpcmem_slab;
    size_t rpcmem_slab_sz;
} LoadedModel;

static size_t dtype_size(Qnn_DataType_t dt) {
    switch (dt) {
        case QNN_DATATYPE_FLOAT_32:
        case QNN_DATATYPE_INT_32:
        case QNN_DATATYPE_UINT_32:
            return 4;
        case QNN_DATATYPE_FLOAT_16:
        case QNN_DATATYPE_UFIXED_POINT_16:
        case QNN_DATATYPE_SFIXED_POINT_16:
        case QNN_DATATYPE_INT_16:
        case QNN_DATATYPE_UINT_16:
            return 2;
        case QNN_DATATYPE_UFIXED_POINT_8:
        case QNN_DATATYPE_SFIXED_POINT_8:
        case QNN_DATATYPE_INT_8:
        case QNN_DATATYPE_UINT_8:
        case QNN_DATATYPE_BOOL_8:
            return 1;
        default:
            return 4;
    }
}

static void init_tensor_buf(TensorBuf *tb, const Qnn_Tensor_t *src, Qnn_Tensor_t *dst) {
    memset(tb, 0, sizeof(*tb));
    memcpy(dst, src, sizeof(Qnn_Tensor_t));
    uint32_t rank = 0;
    uint32_t *dims = NULL;
    const char *name = "";
    Qnn_DataType_t dt = QNN_DATATYPE_FLOAT_32;
    Qnn_QuantizeParams_t qp = QNN_QUANTIZE_PARAMS_INIT;

    if (src->version == QNN_TENSOR_VERSION_1) {
        rank = src->v1.rank;
        dims = src->v1.dimensions;
        name = src->v1.name ? src->v1.name : "";
        dt = src->v1.dataType;
        qp = src->v1.quantizeParams;
    } else if (src->version == QNN_TENSOR_VERSION_2) {
        rank = src->v2.rank;
        dims = src->v2.dimensions;
        name = src->v2.name ? src->v2.name : "";
        dt = src->v2.dataType;
        qp = src->v2.quantizeParams;
    }
    size_t elems = 1;
    for (uint32_t i = 0; i < rank && i < 8; i++) { tb->dims[i] = dims[i]; elems *= dims[i]; }
    size_t bsz = elems * dtype_size(dt);
    void *buf = calloc(1, bsz > 0 ? bsz : 16);

    tb->rank = rank;
    tb->num_elems = elems;
    tb->byte_size = bsz;
    tb->dtype = dt;
    tb->buf = buf;
    tb->scale = 1.0f;
    tb->offset = 0;
    if (qp.encodingDefinition == QNN_DEFINITION_DEFINED &&
        qp.quantizationEncoding == QNN_QUANTIZATION_ENCODING_SCALE_OFFSET) {
        tb->scale = qp.scaleOffsetEncoding.scale;
        tb->offset = qp.scaleOffsetEncoding.offset;
    }
    snprintf(tb->name, sizeof(tb->name), "%s", name);

    if (dst->version == QNN_TENSOR_VERSION_1) {
        dst->v1.name = tb->name;
        dst->v1.dimensions = tb->dims;
        dst->v1.memType = QNN_TENSORMEMTYPE_RAW;
        dst->v1.clientBuf.data = buf;
        dst->v1.clientBuf.dataSize = (uint32_t)bsz;
    } else if (dst->version == QNN_TENSOR_VERSION_2) {
        dst->v2.name = tb->name;
        dst->v2.dimensions = tb->dims;
        dst->v2.isDynamicDimensions = NULL;
        dst->v2.memType = QNN_TENSORMEMTYPE_RAW;
        dst->v2.clientBuf.data = buf;
        dst->v2.clientBuf.dataSize = (uint32_t)bsz;
    }
}

static int load_f32_into_tensor(const char *path, TensorBuf *tb) {
    FILE *fp = fopen(path, "rb");
    if (!fp) {
        fprintf(stderr, "ERR open input %s\n", path);
        return -1;
    }
    if (tb->dtype == QNN_DATATYPE_FLOAT_32) {
        size_t n = fread(tb->buf, 1, tb->byte_size, fp);
        fclose(fp);
        return (n == tb->byte_size) ? 0 : -1;
    }
    float *tmp = (float *)malloc(tb->num_elems * sizeof(float));
    if (!tmp) { fclose(fp); return -1; }
    size_t n = fread(tmp, sizeof(float), tb->num_elems, fp);
    fclose(fp);
    if (n != tb->num_elems) {
        fprintf(stderr, "ERR read %s got %zu expected %zu\n", path, n, tb->num_elems);
        free(tmp);
        return -1;
    }
    float inv_s = (tb->scale != 0.0f) ? (1.0f / tb->scale) : 1.0f;
    if (tb->dtype == QNN_DATATYPE_FLOAT_16) {
        uint16_t *dst = (uint16_t *)tb->buf;
        for (size_t i = 0; i < tb->num_elems; i++) dst[i] = f32_to_f16(tmp[i]);
    } else if (tb->dtype == QNN_DATATYPE_UFIXED_POINT_16) {
        uint16_t *dst = (uint16_t *)tb->buf;
        for (size_t i = 0; i < tb->num_elems; i++) {
            float v = roundf(tmp[i] * inv_s) - (float)tb->offset;
            if (v < 0.0f) v = 0.0f;
            if (v > 65535.0f) v = 65535.0f;
            dst[i] = (uint16_t)v;
        }
    } else if (tb->dtype == QNN_DATATYPE_UFIXED_POINT_8) {
        uint8_t *dst = (uint8_t *)tb->buf;
        for (size_t i = 0; i < tb->num_elems; i++) {
            float v = roundf(tmp[i] * inv_s) - (float)tb->offset;
            if (v < 0.0f) v = 0.0f;
            if (v > 255.0f) v = 255.0f;
            dst[i] = (uint8_t)v;
        }
    } else if (tb->dtype == QNN_DATATYPE_SFIXED_POINT_16) {
        int16_t *dst = (int16_t *)tb->buf;
        for (size_t i = 0; i < tb->num_elems; i++) {
            float v = roundf(tmp[i] * inv_s) - (float)tb->offset;
            if (v < -32768.0f) v = -32768.0f;
            if (v > 32767.0f) v = 32767.0f;
            dst[i] = (int16_t)v;
        }
    } else if (tb->dtype == QNN_DATATYPE_SFIXED_POINT_8) {
        int8_t *dst = (int8_t *)tb->buf;
        for (size_t i = 0; i < tb->num_elems; i++) {
            float v = roundf(tmp[i] * inv_s) - (float)tb->offset;
            if (v < -128.0f) v = -128.0f;
            if (v > 127.0f) v = 127.0f;
            dst[i] = (int8_t)v;
        }
    }
    free(tmp);
    return 0;
}

static int save_tensor_as_f32(const char *path, TensorBuf *tb) {
    FILE *fp = fopen(path, "wb");
    if (!fp) return -1;
    if (tb->dtype == QNN_DATATYPE_FLOAT_32) {
        fwrite(tb->buf, 1, tb->byte_size, fp);
        fclose(fp);
        return 0;
    }
    float *tmp = (float *)malloc(tb->num_elems * sizeof(float));
    if (!tmp) { fclose(fp); return -1; }
    if (tb->dtype == QNN_DATATYPE_FLOAT_16) {
        uint16_t *src = (uint16_t *)tb->buf;
        for (size_t i = 0; i < tb->num_elems; i++) tmp[i] = f16_to_f32(src[i]);
    } else if (tb->dtype == QNN_DATATYPE_UFIXED_POINT_16) {
        uint16_t *src = (uint16_t *)tb->buf;
        for (size_t i = 0; i < tb->num_elems; i++) tmp[i] = ((float)src[i] + (float)tb->offset) * tb->scale;
    } else if (tb->dtype == QNN_DATATYPE_UFIXED_POINT_8) {
        uint8_t *src = (uint8_t *)tb->buf;
        for (size_t i = 0; i < tb->num_elems; i++) tmp[i] = ((float)src[i] + (float)tb->offset) * tb->scale;
    } else if (tb->dtype == QNN_DATATYPE_SFIXED_POINT_16) {
        int16_t *src = (int16_t *)tb->buf;
        for (size_t i = 0; i < tb->num_elems; i++) tmp[i] = ((float)src[i] + (float)tb->offset) * tb->scale;
    } else if (tb->dtype == QNN_DATATYPE_SFIXED_POINT_8) {
        int8_t *src = (int8_t *)tb->buf;
        for (size_t i = 0; i < tb->num_elems; i++) tmp[i] = ((float)src[i] + (float)tb->offset) * tb->scale;
    }
    fwrite(tmp, sizeof(float), tb->num_elems, fp);
    free(tmp);
    fclose(fp);
    return 0;
}

static void f32_to_ufixed16_neon(const float *src, uint16_t *dst, size_t count, float inv_s, int32_t offset) {
    float32x4_t v_invs = vdupq_n_f32(inv_s);
    int32x4_t v_off = vdupq_n_s32(offset);
    size_t i = 0;
    for (; i + 8 <= count; i += 8) {
        float32x4_t a0 = vmulq_f32(vld1q_f32(src + i), v_invs);
        float32x4_t a1 = vmulq_f32(vld1q_f32(src + i + 4), v_invs);
        int32x4_t q0 = vsubq_s32(vcvtaq_s32_f32(a0), v_off);
        int32x4_t q1 = vsubq_s32(vcvtaq_s32_f32(a1), v_off);
        uint16x4_t u0 = vqmovun_s32(q0);
        uint16x4_t u1 = vqmovun_s32(q1);
        vst1q_u16(dst + i, vcombine_u16(u0, u1));
    }
    for (; i < count; i++) {
        float v = roundf(src[i] * inv_s) - (float)offset;
        if (v < 0.0f) v = 0.0f;
        if (v > 65535.0f) v = 65535.0f;
        dst[i] = (uint16_t)v;
    }
}

static void f16_to_ufixed16_neon(const uint16_t *src, uint16_t *dst, size_t count, float inv_s, int32_t offset) {
    float32x4_t v_invs = vdupq_n_f32(inv_s);
    int32x4_t v_off = vdupq_n_s32(offset);
    size_t i = 0;
    for (; i + 8 <= count; i += 8) {
        float16x8_t h = vld1q_f16((const __fp16 *)(src + i));
        float32x4_t a0 = vmulq_f32(vcvt_f32_f16(vget_low_f16(h)), v_invs);
        float32x4_t a1 = vmulq_f32(vcvt_f32_f16(vget_high_f16(h)), v_invs);
        int32x4_t q0 = vsubq_s32(vcvtaq_s32_f32(a0), v_off);
        int32x4_t q1 = vsubq_s32(vcvtaq_s32_f32(a1), v_off);
        vst1q_u16(dst + i, vcombine_u16(vqmovun_s32(q0), vqmovun_s32(q1)));
    }
    for (; i < count; i++) {
        float v = roundf(f16_to_f32(src[i]) * inv_s) - (float)offset;
        if (v < 0.0f) v = 0.0f;
        if (v > 65535.0f) v = 65535.0f;
        dst[i] = (uint16_t)v;
    }
}

static void f32_to_f16_neon(const float *src, uint16_t *dst, size_t count) {
    size_t i = 0;
    for (; i + 8 <= count; i += 8) {
        float16x4_t h0 = vcvt_f16_f32(vld1q_f32(src + i));
        float16x4_t h1 = vcvt_f16_f32(vld1q_f32(src + i + 4));
        vst1q_f16((__fp16 *)(dst + i), vcombine_f16(h0, h1));
    }
    for (; i < count; i++) dst[i] = f32_to_f16(src[i]);
}

static void load_f32_from_ptr(const float *src, TensorBuf *tb) {
    if (tb->dtype == QNN_DATATYPE_FLOAT_32) {
        memcpy(tb->buf, src, tb->byte_size);
        return;
    }
    float inv_s = (tb->scale != 0.0f) ? (1.0f / tb->scale) : 1.0f;
    if (tb->dtype == QNN_DATATYPE_FLOAT_16) {
        f32_to_f16_neon(src, (uint16_t *)tb->buf, tb->num_elems);
    } else if (tb->dtype == QNN_DATATYPE_UFIXED_POINT_16) {
        f32_to_ufixed16_neon(src, (uint16_t *)tb->buf, tb->num_elems, inv_s, tb->offset);
    } else if (tb->dtype == QNN_DATATYPE_UFIXED_POINT_8) {
        uint8_t *dst = (uint8_t *)tb->buf;
        for (size_t i = 0; i < tb->num_elems; i++) {
            float v = roundf(src[i] * inv_s) - (float)tb->offset;
            if (v < 0.0f) v = 0.0f;
            if (v > 255.0f) v = 255.0f;
            dst[i] = (uint8_t)v;
        }
    } else if (tb->dtype == QNN_DATATYPE_SFIXED_POINT_16) {
        int16_t *dst = (int16_t *)tb->buf;
        for (size_t i = 0; i < tb->num_elems; i++) {
            float v = roundf(src[i] * inv_s) - (float)tb->offset;
            if (v < -32768.0f) v = -32768.0f;
            if (v > 32767.0f) v = 32767.0f;
            dst[i] = (int16_t)v;
        }
    } else if (tb->dtype == QNN_DATATYPE_SFIXED_POINT_8) {
        int8_t *dst = (int8_t *)tb->buf;
        for (size_t i = 0; i < tb->num_elems; i++) {
            float v = roundf(src[i] * inv_s) - (float)tb->offset;
            if (v < -128.0f) v = -128.0f;
            if (v > 127.0f) v = 127.0f;
            dst[i] = (int8_t)v;
        }
    }
}

static void save_tensor_to_ptr(float *dst, const TensorBuf *tb) {
    if (tb->dtype == QNN_DATATYPE_FLOAT_32) {
        memcpy(dst, tb->buf, tb->byte_size);
        return;
    }
    if (tb->dtype == QNN_DATATYPE_FLOAT_16) {
        const uint16_t *src = (const uint16_t *)tb->buf;
        for (size_t i = 0; i < tb->num_elems; i++) dst[i] = f16_to_f32(src[i]);
    } else if (tb->dtype == QNN_DATATYPE_UFIXED_POINT_16) {
        const uint16_t *src = (const uint16_t *)tb->buf;
        for (size_t i = 0; i < tb->num_elems; i++) dst[i] = ((float)src[i] + (float)tb->offset) * tb->scale;
    } else if (tb->dtype == QNN_DATATYPE_UFIXED_POINT_8) {
        const uint8_t *src = (const uint8_t *)tb->buf;
        for (size_t i = 0; i < tb->num_elems; i++) dst[i] = ((float)src[i] + (float)tb->offset) * tb->scale;
    } else if (tb->dtype == QNN_DATATYPE_SFIXED_POINT_16) {
        const int16_t *src = (const int16_t *)tb->buf;
        for (size_t i = 0; i < tb->num_elems; i++) dst[i] = ((float)src[i] + (float)tb->offset) * tb->scale;
    } else if (tb->dtype == QNN_DATATYPE_SFIXED_POINT_8) {
        const int8_t *src = (const int8_t *)tb->buf;
        for (size_t i = 0; i < tb->num_elems; i++) dst[i] = ((float)src[i] + (float)tb->offset) * tb->scale;
    }
}

static void load_f32_slice(const float *src, TensorBuf *tb, size_t dst_off, size_t count) {
    if (tb->dtype == QNN_DATATYPE_FLOAT_32) {
        memcpy((float *)tb->buf + dst_off, src, count * sizeof(float));
        return;
    }
    float inv_s = (tb->scale != 0.0f) ? (1.0f / tb->scale) : 1.0f;
    if (tb->dtype == QNN_DATATYPE_FLOAT_16) {
        f32_to_f16_neon(src, (uint16_t *)tb->buf + dst_off, count);
    } else if (tb->dtype == QNN_DATATYPE_UFIXED_POINT_16) {
        f32_to_ufixed16_neon(src, (uint16_t *)tb->buf + dst_off, count, inv_s, tb->offset);
    } else if (tb->dtype == QNN_DATATYPE_UFIXED_POINT_8) {
        uint8_t *dst = (uint8_t *)tb->buf + dst_off;
        for (size_t i = 0; i < count; i++) {
            float v = roundf(src[i] * inv_s) - (float)tb->offset;
            if (v < 0.0f) v = 0.0f;
            if (v > 255.0f) v = 255.0f;
            dst[i] = (uint8_t)v;
        }
    } else if (tb->dtype == QNN_DATATYPE_SFIXED_POINT_16) {
        int16_t *dst = (int16_t *)tb->buf + dst_off;
        for (size_t i = 0; i < count; i++) {
            float v = roundf(src[i] * inv_s) - (float)tb->offset;
            if (v < -32768.0f) v = -32768.0f;
            if (v > 32767.0f) v = 32767.0f;
            dst[i] = (int16_t)v;
        }
    } else if (tb->dtype == QNN_DATATYPE_SFIXED_POINT_8) {
        int8_t *dst = (int8_t *)tb->buf + dst_off;
        for (size_t i = 0; i < count; i++) {
            float v = roundf(src[i] * inv_s) - (float)tb->offset;
            if (v < -128.0f) v = -128.0f;
            if (v > 127.0f) v = 127.0f;
            dst[i] = (int8_t)v;
        }
    }
}

static void save_tensor_slice(float *dst, const TensorBuf *tb, size_t src_off, size_t count) {
    if (tb->dtype == QNN_DATATYPE_FLOAT_32) {
        memcpy(dst, (const float *)tb->buf + src_off, count * sizeof(float));
        return;
    }
    if (tb->dtype == QNN_DATATYPE_FLOAT_16) {
        const uint16_t *src = (const uint16_t *)tb->buf + src_off;
        for (size_t i = 0; i < count; i++) dst[i] = f16_to_f32(src[i]);
    } else if (tb->dtype == QNN_DATATYPE_UFIXED_POINT_16) {
        const uint16_t *src = (const uint16_t *)tb->buf + src_off;
        for (size_t i = 0; i < count; i++) dst[i] = ((float)src[i] + (float)tb->offset) * tb->scale;
    } else if (tb->dtype == QNN_DATATYPE_UFIXED_POINT_8) {
        const uint8_t *src = (const uint8_t *)tb->buf + src_off;
        for (size_t i = 0; i < count; i++) dst[i] = ((float)src[i] + (float)tb->offset) * tb->scale;
    } else if (tb->dtype == QNN_DATATYPE_SFIXED_POINT_16) {
        const int16_t *src = (const int16_t *)tb->buf + src_off;
        for (size_t i = 0; i < count; i++) dst[i] = ((float)src[i] + (float)tb->offset) * tb->scale;
    } else if (tb->dtype == QNN_DATATYPE_SFIXED_POINT_8) {
        const int8_t *src = (const int8_t *)tb->buf + src_off;
        for (size_t i = 0; i < count; i++) dst[i] = ((float)src[i] + (float)tb->offset) * tb->scale;
    }
}

static void zero_tensor_buf(TensorBuf *tb) {
    if (tb->dtype == QNN_DATATYPE_FLOAT_32 || tb->dtype == QNN_DATATYPE_FLOAT_16) {
        memset(tb->buf, 0, tb->byte_size);
        return;
    }
    float v = -(float)tb->offset;
    if (tb->dtype == QNN_DATATYPE_UFIXED_POINT_16) {
        if (v < 0.0f) v = 0.0f;
        if (v > 65535.0f) v = 65535.0f;
        uint16_t q = (uint16_t)v;
        uint16_t *dst = (uint16_t *)tb->buf;
        for (size_t i = 0; i < tb->num_elems; i++) dst[i] = q;
    } else if (tb->dtype == QNN_DATATYPE_UFIXED_POINT_8) {
        if (v < 0.0f) v = 0.0f;
        if (v > 255.0f) v = 255.0f;
        memset(tb->buf, (uint8_t)v, tb->byte_size);
    } else if (tb->dtype == QNN_DATATYPE_SFIXED_POINT_16) {
        if (v < -32768.0f) v = -32768.0f;
        if (v > 32767.0f) v = 32767.0f;
        int16_t q = (int16_t)v;
        int16_t *dst = (int16_t *)tb->buf;
        for (size_t i = 0; i < tb->num_elems; i++) dst[i] = q;
    } else if (tb->dtype == QNN_DATATYPE_SFIXED_POINT_8) {
        if (v < -128.0f) v = -128.0f;
        if (v > 127.0f) v = 127.0f;
        memset(tb->buf, (int8_t)v, tb->byte_size);
    }
}

static int argmax_tensor(const TensorBuf *tb) {
    size_t best_i = 0;
    float best_v = -1e38f;
    if (tb->dtype == QNN_DATATYPE_FLOAT_32) {
        const float *src = (const float *)tb->buf;
        for (size_t i = 0; i < tb->num_elems; i++) {
            if (src[i] > best_v) { best_v = src[i]; best_i = i; }
        }
    } else if (tb->dtype == QNN_DATATYPE_FLOAT_16) {
        const uint16_t *src = (const uint16_t *)tb->buf;
        for (size_t i = 0; i < tb->num_elems; i++) {
            float v = f16_to_f32(src[i]);
            if (v > best_v) { best_v = v; best_i = i; }
        }
    } else if (tb->dtype == QNN_DATATYPE_UFIXED_POINT_16) {
        const uint16_t *src = (const uint16_t *)tb->buf;
        uint16_t best_q = tb->num_elems ? src[0] : 0;
        for (size_t i = 1; i < tb->num_elems; i++) {
            if (src[i] > best_q) { best_q = src[i]; best_i = i; }
        }
        return (int)best_i;
    } else if (tb->dtype == QNN_DATATYPE_SFIXED_POINT_16) {
        const int16_t *src = (const int16_t *)tb->buf;
        int16_t best_q = tb->num_elems ? src[0] : 0;
        for (size_t i = 1; i < tb->num_elems; i++) {
            if (src[i] > best_q) { best_q = src[i]; best_i = i; }
        }
        return (int)best_i;
    } else if (tb->dtype == QNN_DATATYPE_UFIXED_POINT_8) {
        const uint8_t *src = (const uint8_t *)tb->buf;
        uint8_t best_q = tb->num_elems ? src[0] : 0;
        for (size_t i = 1; i < tb->num_elems; i++) {
            if (src[i] > best_q) { best_q = src[i]; best_i = i; }
        }
        return (int)best_i;
    } else if (tb->dtype == QNN_DATATYPE_SFIXED_POINT_8) {
        const int8_t *src = (const int8_t *)tb->buf;
        int8_t best_q = tb->num_elems ? src[0] : 0;
        for (size_t i = 1; i < tb->num_elems; i++) {
            if (src[i] > best_q) { best_q = src[i]; best_i = i; }
        }
        return (int)best_i;
    }
    return (int)best_i;
}

static int find_in_idx(const LoadedModel *lm, const char *name) {
    for (uint32_t i = 0; i < lm->num_in; i++) {
        if (strcmp(lm->ins[i].name, name) == 0) return (int)i;
    }
    return -1;
}

static int find_out_idx(const LoadedModel *lm, const char *name) {
    for (uint32_t i = 0; i < lm->num_out; i++) {
        if (strcmp(lm->outs[i].name, name) == 0) return (int)i;
    }
    return -1;
}

static void set_qnn_tensor_memhandle(Qnn_Tensor_t *qt, Qnn_MemHandle_t mh) {
    if (qt->version == QNN_TENSOR_VERSION_1) {
        qt->v1.memType = QNN_TENSORMEMTYPE_MEMHANDLE;
        qt->v1.memHandle = mh;
    } else if (qt->version == QNN_TENSOR_VERSION_2) {
        qt->v2.memType = QNN_TENSORMEMTYPE_MEMHANDLE;
        qt->v2.memHandle = mh;
    }
}

static void register_model_rpcmem(const QNN_INTERFACE_VER_TYPE *qnn, LoadedModel *lm, int m_idx) {
    if (!g_rpcmem_ready || !qnn->memRegister) return;
    const char *disable = getenv("QNN_DISABLE_RPCMEM");
    if (disable && disable[0] == '1') return;

    size_t slab_sz = 0;
    size_t in_offs[MAX_TENSORS], out_offs[MAX_TENSORS];
    for (uint32_t i = 0; i < lm->num_in; i++) {
        slab_sz = (slab_sz + 63u) & ~(size_t)63u;
        in_offs[i] = slab_sz;
        slab_sz += lm->ins[i].byte_size ? lm->ins[i].byte_size : 64u;
    }
    for (uint32_t i = 0; i < lm->num_out; i++) {
        slab_sz = (slab_sz + 63u) & ~(size_t)63u;
        out_offs[i] = slab_sz;
        slab_sz += lm->outs[i].byte_size ? lm->outs[i].byte_size : 64u;
    }
    slab_sz = (slab_sz + 4095u) & ~(size_t)4095u;
    if (slab_sz == 0) return;

    void *slab = g_rpcmem_alloc(25, 1, (int)slab_sz);
    int slab_fd = slab ? g_rpcmem_to_fd(slab) : -1;
    if (slab && slab_fd >= 0) {
        memset(slab, 0, slab_sz);
        int ok = 1;
        uint32_t reg_in = 0, reg_out = 0;
        Qnn_ErrorHandle_t last_rc = QNN_SUCCESS;

        for (uint32_t i = 0; i < lm->num_in && ok; i++) {
            TensorBuf *tb = &lm->ins[i];
            QnnMemHtp_Descriptor_t htp_desc;
            memset(&htp_desc, 0, sizeof(htp_desc));
            htp_desc.type = QNN_HTP_MEM_SHARED_BUFFER;
            htp_desc.size = (uint64_t)slab_sz;
            htp_desc.sharedBufferConfig.fd = slab_fd;
            htp_desc.sharedBufferConfig.offset = (uint64_t)in_offs[i];

            Qnn_MemDescriptor_t mdesc = QNN_MEM_DESCRIPTOR_INIT;
            mdesc.memShape.numDim = tb->rank;
            mdesc.memShape.dimSize = tb->dims;
            mdesc.memShape.shapeConfig = NULL;
            mdesc.dataType = tb->dtype;
            mdesc.memType = QNN_MEM_TYPE_CUSTOM;
            mdesc.customInfo = &htp_desc;

            Qnn_MemHandle_t mh = NULL;
            last_rc = qnn->memRegister(lm->ctx, &mdesc, 1, &mh);
            if (last_rc != QNN_SUCCESS || !mh) {
                ok = 0;
            } else {
                tb->mem_handle = mh;
                reg_in++;
            }
        }
        for (uint32_t i = 0; i < lm->num_out && ok; i++) {
            TensorBuf *tb = &lm->outs[i];
            QnnMemHtp_Descriptor_t htp_desc;
            memset(&htp_desc, 0, sizeof(htp_desc));
            htp_desc.type = QNN_HTP_MEM_SHARED_BUFFER;
            htp_desc.size = (uint64_t)slab_sz;
            htp_desc.sharedBufferConfig.fd = slab_fd;
            htp_desc.sharedBufferConfig.offset = (uint64_t)out_offs[i];

            Qnn_MemDescriptor_t mdesc = QNN_MEM_DESCRIPTOR_INIT;
            mdesc.memShape.numDim = tb->rank;
            mdesc.memShape.dimSize = tb->dims;
            mdesc.memShape.shapeConfig = NULL;
            mdesc.dataType = tb->dtype;
            mdesc.memType = QNN_MEM_TYPE_CUSTOM;
            mdesc.customInfo = &htp_desc;

            Qnn_MemHandle_t mh = NULL;
            last_rc = qnn->memRegister(lm->ctx, &mdesc, 1, &mh);
            if (last_rc != QNN_SUCCESS || !mh) {
                ok = 0;
            } else {
                tb->mem_handle = mh;
                reg_out++;
            }
        }

        if (ok) {
            lm->rpcmem_slab = slab;
            lm->rpcmem_slab_sz = slab_sz;
            for (uint32_t i = 0; i < lm->num_in; i++) {
                if (lm->ins[i].buf) free(lm->ins[i].buf);
                lm->ins[i].buf = (uint8_t *)slab + in_offs[i];
                lm->ins[i].is_rpcmem = 1;
                set_qnn_tensor_memhandle(&lm->q_ins[i], lm->ins[i].mem_handle);
            }
            for (uint32_t i = 0; i < lm->num_out; i++) {
                if (lm->outs[i].buf) free(lm->outs[i].buf);
                lm->outs[i].buf = (uint8_t *)slab + out_offs[i];
                lm->outs[i].is_rpcmem = 1;
                set_qnn_tensor_memhandle(&lm->q_outs[i], lm->outs[i].mem_handle);
            }
            fprintf(stderr, "RPCMEM[%d] SHARED_BUFFER zero-copy registered (%u in + %u out, %.2f MB)\n",
                    m_idx, lm->num_in, lm->num_out, slab_sz / (1024.0 * 1024.0));
            return;
        } else {
            fprintf(stderr, "RPCMEM[%d] SHARED_BUFFER failed rc=%lu, rolling back to ION per-tensor\n",
                    m_idx, (unsigned long)last_rc);
            for (uint32_t i = 0; i < reg_in; i++) {
                if (lm->ins[i].mem_handle && qnn->memDeRegister) qnn->memDeRegister(&lm->ins[i].mem_handle, 1);
                lm->ins[i].mem_handle = NULL;
            }
            for (uint32_t i = 0; i < reg_out; i++) {
                if (lm->outs[i].mem_handle && qnn->memDeRegister) qnn->memDeRegister(&lm->outs[i].mem_handle, 1);
                lm->outs[i].mem_handle = NULL;
            }
            g_rpcmem_free(slab);
        }
    } else if (slab) {
        g_rpcmem_free(slab);
    }

    uint32_t ion_ok = 0;
    for (int io = 0; io < 2; io++) {
        uint32_t cnt = (io == 0) ? lm->num_in : lm->num_out;
        TensorBuf *arr = (io == 0) ? lm->ins : lm->outs;
        Qnn_Tensor_t *qarr = (io == 0) ? lm->q_ins : lm->q_outs;
        for (uint32_t i = 0; i < cnt; i++) {
            TensorBuf *tb = &arr[i];
            size_t bsz = (tb->byte_size + 4095u) & ~(size_t)4095u;
            if (bsz == 0) bsz = 4096u;
            void *p = g_rpcmem_alloc(25, 1, (int)bsz);
            int fd = p ? g_rpcmem_to_fd(p) : -1;
            if (!p || fd < 0) { if (p) g_rpcmem_free(p); continue; }
            memset(p, 0, bsz);
            Qnn_MemDescriptor_t mdesc = QNN_MEM_DESCRIPTOR_INIT;
            mdesc.memShape.numDim = tb->rank;
            mdesc.memShape.dimSize = tb->dims;
            mdesc.memShape.shapeConfig = NULL;
            mdesc.dataType = tb->dtype;
            mdesc.memType = QNN_MEM_TYPE_ION;
            mdesc.ionInfo.fd = fd;
            Qnn_MemHandle_t mh = NULL;
            if (qnn->memRegister(lm->ctx, &mdesc, 1, &mh) == QNN_SUCCESS && mh) {
                if (tb->buf) free(tb->buf);
                tb->buf = p;
                tb->ion_buf = p;
                tb->mem_handle = mh;
                tb->is_rpcmem = 1;
                set_qnn_tensor_memhandle(&qarr[i], mh);
                ion_ok++;
            } else {
                g_rpcmem_free(p);
            }
        }
    }
    fprintf(stderr, "RPCMEM[%d] ION fallback registered %u/%u tensors\n",
            m_idx, ion_ok, lm->num_in + lm->num_out);
}

static void unregister_model_rpcmem(const QNN_INTERFACE_VER_TYPE *qnn, LoadedModel *lm) {
    for (uint32_t i = 0; i < lm->num_in; i++) {
        if (lm->ins[i].mem_handle && qnn->memDeRegister) qnn->memDeRegister(&lm->ins[i].mem_handle, 1);
        if (lm->ins[i].ion_buf && g_rpcmem_free) g_rpcmem_free(lm->ins[i].ion_buf);
    }
    for (uint32_t i = 0; i < lm->num_out; i++) {
        if (lm->outs[i].mem_handle && qnn->memDeRegister) qnn->memDeRegister(&lm->outs[i].mem_handle, 1);
        if (lm->outs[i].ion_buf && g_rpcmem_free) g_rpcmem_free(lm->outs[i].ion_buf);
    }
    if (lm->rpcmem_slab && g_rpcmem_free) g_rpcmem_free(lm->rpcmem_slab);
}

static int tensors_same_layout(const TensorBuf *a, const TensorBuf *b) {
    return a->dtype == b->dtype && a->scale == b->scale && a->offset == b->offset;
}

static void copy_tensor_slice(const TensorBuf *src, size_t src_off, TensorBuf *dst, size_t dst_off, size_t count) {
    if (tensors_same_layout(src, dst)) {
        size_t esz = dtype_size(src->dtype);
        memcpy((uint8_t *)dst->buf + dst_off * esz, (const uint8_t *)src->buf + src_off * esz, count * esz);
        return;
    }
    if (src->dtype == QNN_DATATYPE_FLOAT_16 && dst->dtype == QNN_DATATYPE_UFIXED_POINT_16) {
        float inv_s = (dst->scale != 0.0f) ? (1.0f / dst->scale) : 1.0f;
        f16_to_ufixed16_neon((const uint16_t *)src->buf + src_off, (uint16_t *)dst->buf + dst_off, count, inv_s, dst->offset);
        return;
    }
    float tmp[4096];
    size_t done = 0;
    while (done < count) {
        size_t chunk = count - done;
        if (chunk > 4096) chunk = 4096;
        save_tensor_slice(tmp, src, src_off + done, chunk);
        load_f32_slice(tmp, dst, dst_off + done, chunk);
        done += chunk;
    }
}

static int needs_shm_tensor(const char *name, int is_out) {
    if (is_out) {
        return strcmp(name, "logits") == 0;
    }
    if (strcmp(name, "x") == 0) return 0;
    if (strncmp(name, "cross_k_", 8) == 0 || strncmp(name, "cross_v_", 8) == 0) return 0;
    if (strncmp(name, "past_k_", 7) == 0 || strncmp(name, "past_v_", 7) == 0) return 0;
    return 1;
}

static void *mmap_ro_file(const char *path, size_t *out_sz) {
    int fd = open(path, O_RDONLY);
    if (fd < 0) return NULL;
    struct stat st;
    if (fstat(fd, &st) != 0 || st.st_size <= 0) { close(fd); return NULL; }
    size_t sz = (size_t)st.st_size;
    void *ptr = mmap(NULL, sz, PROT_READ, MAP_PRIVATE, fd, 0);
    close(fd);
    if (ptr == MAP_FAILED) return NULL;
    *out_sz = sz;
    return ptr;
}

typedef Qnn_ErrorHandle_t (*QnnInterfaceGetProvidersFn)(const QnnInterface_t ***providerList, uint32_t *numProviders);
typedef Qnn_ErrorHandle_t (*QnnSystemInterfaceGetProvidersFn)(const QnnSystemInterface_t ***providerList, uint32_t *numProviders);

int main(int argc, char **argv) {
    if (argc < 2) {
        fprintf(stderr, "Usage: %s <ctx0.bin> [ctx1.bin ...]\n", argv[0]);
        return 1;
    }
    const char *backend_lib_name = getenv("QNN_BACKEND_LIB");
    if (!backend_lib_name || !backend_lib_name[0]) backend_lib_name = "libQnnHtp.so";
    int is_gpu = (strstr(backend_lib_name, "Gpu") != NULL);

    void *be_lib = dlopen(backend_lib_name, RTLD_NOW);
    void *sys_lib = dlopen("libQnnSystem.so", RTLD_NOW);
    if (!be_lib || !sys_lib) {
        fprintf(stderr, "dlopen(%s) failed: %s\n", backend_lib_name, dlerror());
        return 2;
    }
    QnnInterfaceGetProvidersFn get_prov = (QnnInterfaceGetProvidersFn)dlsym(be_lib, "QnnInterface_getProviders");
    QnnSystemInterfaceGetProvidersFn get_sys_prov = (QnnSystemInterfaceGetProvidersFn)dlsym(sys_lib, "QnnSystemInterface_getProviders");
    const QnnInterface_t **provs = NULL; uint32_t nprov = 0;
    const QnnSystemInterface_t **sprovs = NULL; uint32_t nsprov = 0;
    if (!get_prov || get_prov(&provs, &nprov) != QNN_SUCCESS || nprov == 0) {
        fprintf(stderr, "QnnInterface_getProviders failed\n"); return 3;
    }
    if (!get_sys_prov || get_sys_prov(&sprovs, &nsprov) != QNN_SUCCESS || nsprov == 0) {
        fprintf(stderr, "QnnSystemInterface_getProviders failed\n"); return 4;
    }
    const QNN_INTERFACE_VER_TYPE *qnn = &provs[0]->QNN_INTERFACE_VER_NAME;
    const QNN_SYSTEM_INTERFACE_VER_TYPE *qsys = &sprovs[0]->QNN_SYSTEM_INTERFACE_VER_NAME;

    Qnn_BackendHandle_t backend = NULL;
    Qnn_DeviceHandle_t device = NULL;
    if (qnn->backendCreate(NULL, NULL, &backend) != QNN_SUCCESS) {
        fprintf(stderr, "backendCreate failed\n"); return 5;
    }
    if (!is_gpu && qnn->deviceCreate && qnn->deviceCreate(NULL, NULL, &device) != QNN_SUCCESS) {
        fprintf(stderr, "deviceCreate failed\n"); return 6;
    }

    if (!is_gpu && qnn->deviceGetInfrastructure) {
        QnnDevice_Infrastructure_t dev_infra = NULL;
        if (qnn->deviceGetInfrastructure(&dev_infra) == QNN_SUCCESS && dev_infra) {
            QnnHtpDevice_Infrastructure_t *htp_infra = (QnnHtpDevice_Infrastructure_t *)dev_infra;
            if (htp_infra->infraType == QNN_HTP_DEVICE_INFRASTRUCTURE_TYPE_PERF) {
                QnnHtpDevice_PerfInfrastructure_t *perf = &htp_infra->perfInfra;
                uint32_t power_cfg_id = 0;
                if (perf->createPowerConfigId && perf->createPowerConfigId(0, 0, &power_cfg_id) == QNN_SUCCESS) {
                    QnnHtpPerfInfrastructure_PowerConfig_t dcvs = QNN_HTP_PERF_INFRASTRUCTURE_POWER_CONFIG_INIT;
                    dcvs.option = QNN_HTP_PERF_INFRASTRUCTURE_POWER_CONFIGOPTION_DCVS_V3;
                    dcvs.dcvsV3Config.contextId = power_cfg_id;
                    dcvs.dcvsV3Config.setDcvsEnable = 1;
                    dcvs.dcvsV3Config.dcvsEnable = 0;
                    dcvs.dcvsV3Config.powerMode = QNN_HTP_PERF_INFRASTRUCTURE_POWERMODE_PERFORMANCE_MODE;
                    dcvs.dcvsV3Config.setSleepLatency = 1;
                    dcvs.dcvsV3Config.sleepLatency = 40;
                    dcvs.dcvsV3Config.setSleepDisable = 1;
                    dcvs.dcvsV3Config.sleepDisable = 1;
                    dcvs.dcvsV3Config.setBusParams = 1;
                    dcvs.dcvsV3Config.busVoltageCornerMin = DCVS_VOLTAGE_VCORNER_MAX_VOLTAGE_CORNER;
                    dcvs.dcvsV3Config.busVoltageCornerTarget = DCVS_VOLTAGE_VCORNER_MAX_VOLTAGE_CORNER;
                    dcvs.dcvsV3Config.busVoltageCornerMax = DCVS_VOLTAGE_VCORNER_MAX_VOLTAGE_CORNER;
                    dcvs.dcvsV3Config.setCoreParams = 1;
                    dcvs.dcvsV3Config.coreVoltageCornerMin = DCVS_VOLTAGE_VCORNER_MAX_VOLTAGE_CORNER;
                    dcvs.dcvsV3Config.coreVoltageCornerTarget = DCVS_VOLTAGE_VCORNER_MAX_VOLTAGE_CORNER;
                    dcvs.dcvsV3Config.coreVoltageCornerMax = DCVS_VOLTAGE_VCORNER_MAX_VOLTAGE_CORNER;

                    QnnHtpPerfInfrastructure_PowerConfig_t rpc = QNN_HTP_PERF_INFRASTRUCTURE_POWER_CONFIG_INIT;
                    rpc.option = QNN_HTP_PERF_INFRASTRUCTURE_POWER_CONFIGOPTION_RPC_CONTROL_LATENCY;
                    rpc.rpcControlLatencyConfig = 100;

                    QnnHtpPerfInfrastructure_PowerConfig_t poll = QNN_HTP_PERF_INFRASTRUCTURE_POWER_CONFIG_INIT;
                    poll.option = QNN_HTP_PERF_INFRASTRUCTURE_POWER_CONFIGOPTION_RPC_POLLING_TIME;
                    poll.rpcPollingTimeConfig = QNN_HTP_PERF_INFRASTRUCTURE_POWER_CONFIG_MAX_RPC_POLLING_TIME;

                    const QnnHtpPerfInfrastructure_PowerConfig_t *cfgs_poll[] = { &dcvs, &rpc, &poll, NULL };
                    const QnnHtpPerfInfrastructure_PowerConfig_t *cfgs[] = { &dcvs, &rpc, NULL };
                    if (perf->setPowerConfig(power_cfg_id, cfgs_poll) == QNN_SUCCESS) {
                        fprintf(stderr, "HTP BURST + sleepDisable=1 + RPC_POLLING_TIME=9999 enabled!\n");
                    } else {
                        dcvs.dcvsV3Config.setSleepDisable = 0;
                        dcvs.dcvsV3Config.sleepDisable = 0;
                        if (perf->setPowerConfig(power_cfg_id, cfgs_poll) == QNN_SUCCESS) {
                            fprintf(stderr, "HTP BURST + RPC_POLLING_TIME=9999 enabled (no sleepDisable)!\n");
                        } else if (perf->setPowerConfig(power_cfg_id, cfgs) == QNN_SUCCESS) {
                            fprintf(stderr, "HTP BURST power mode enabled (no poll)!\n");
                        }
                    }

                    QnnHtpPerfInfrastructure_PowerConfig_t hmx_to = QNN_HTP_PERF_INFRASTRUCTURE_POWER_CONFIG_INIT;
                    hmx_to.option = QNN_HTP_PERF_INFRASTRUCTURE_POWER_CONFIGOPTION_HMX_TIMEOUT_INTERVAL_US;
                    hmx_to.hmxTimeoutIntervalUsConfig = 1000000;
                    const QnnHtpPerfInfrastructure_PowerConfig_t *c_hmx_to[] = { &hmx_to, NULL };
                    if (perf->setPowerConfig(power_cfg_id, c_hmx_to) == QNN_SUCCESS) {
                        fprintf(stderr, "HTP HMX_TIMEOUT_INTERVAL_US=1000000 enabled!\n");
                    }
                    QnnHtpPerfInfrastructure_PowerConfig_t hmx_v2 = QNN_HTP_PERF_INFRASTRUCTURE_POWER_CONFIG_INIT;
                    hmx_v2.option = QNN_HTP_PERF_INFRASTRUCTURE_POWER_CONFIGOPTION_HMX_V2;
                    hmx_v2.hmxV2Config.hmxPickDefault = 0;
                    hmx_v2.hmxV2Config.hmxVoltageCornerMin = DCVS_EXP_VCORNER_MAX;
                    hmx_v2.hmxV2Config.hmxVoltageCornerTarget = DCVS_EXP_VCORNER_MAX;
                    hmx_v2.hmxV2Config.hmxVoltageCornerMax = DCVS_EXP_VCORNER_MAX;
                    hmx_v2.hmxV2Config.hmxPerfMode = QNN_HTP_PERF_INFRASTRUCTURE_CLK_PERF_HIGH;
                    const QnnHtpPerfInfrastructure_PowerConfig_t *c_hmx_v2[] = { &hmx_v2, NULL };
                    if (perf->setPowerConfig(power_cfg_id, c_hmx_v2) == QNN_SUCCESS) {
                        fprintf(stderr, "HTP HMX_V2 MAX_CORNER enabled!\n");
                    } else {
                        hmx_v2.hmxV2Config.hmxPickDefault = 1;
                        if (perf->setPowerConfig(power_cfg_id, c_hmx_v2) == QNN_SUCCESS) {
                            fprintf(stderr, "HTP HMX_V2 default-scale enabled!\n");
                        }
                    }
                    QnnHtpPerfInfrastructure_PowerConfig_t ddr = QNN_HTP_PERF_INFRASTRUCTURE_POWER_CONFIG_INIT;
                    ddr.option = QNN_HTP_PERF_INFRASTRUCTURE_POWER_CONFIGOPTION_DDR_PERF_MODE;
                    ddr.ddrPerfModeConfig = 1;
                    const QnnHtpPerfInfrastructure_PowerConfig_t *c_ddr[] = { &ddr, NULL };
                    if (perf->setPowerConfig(power_cfg_id, c_ddr) == QNN_SUCCESS) {
                        fprintf(stderr, "HTP DDR_PERF_MODE=1 enabled!\n");
                    }
                }
            }
        }
    }

    if (!is_gpu) init_rpcmem();

    int num_files = argc - 1;
    int num_models = 0;
    LoadedModel models[MAX_MODELS];
    memset(models, 0, sizeof(models));

    for (int f = 0; f < num_files; f++) {
        double t0 = now_ms();
        int bfd = open(argv[f + 1], O_RDONLY);
        if (bfd < 0) { fprintf(stderr, "Cannot open %s\n", argv[f + 1]); return 7; }
        struct stat st;
        if (fstat(bfd, &st) != 0) { close(bfd); fprintf(stderr, "Stat failed %s\n", argv[f + 1]); return 8; }
        size_t sz = (size_t)st.st_size;
        void *bin = mmap(NULL, sz, PROT_READ, MAP_PRIVATE, bfd, 0);
        close(bfd);
        if (bin == MAP_FAILED) { fprintf(stderr, "mmap failed %s\n", argv[f + 1]); return 8; }

        QnnSystemContext_Handle_t sctx = NULL;
        qsys->systemContextCreate(&sctx);
        const QnnSystemContext_BinaryInfo_t *binfo = NULL;
        Qnn_ContextBinarySize_t binfo_sz = 0;
        if (qsys->systemContextGetBinaryInfo(sctx, bin, (uint64_t)sz, &binfo, &binfo_sz) != QNN_SUCCESS) {
            fprintf(stderr, "systemContextGetBinaryInfo failed for %s\n", argv[f + 1]); return 9;
        }
        uint32_t num_graphs = 0;
        const QnnSystemContext_GraphInfo_t *graphs = NULL;
        if (binfo->version == QNN_SYSTEM_CONTEXT_BINARY_INFO_VERSION_1) {
            num_graphs = binfo->contextBinaryInfoV1.numGraphs;
            graphs = binfo->contextBinaryInfoV1.graphs;
        } else if (binfo->version == QNN_SYSTEM_CONTEXT_BINARY_INFO_VERSION_2) {
            num_graphs = binfo->contextBinaryInfoV2.numGraphs;
            graphs = binfo->contextBinaryInfoV2.graphs;
        } else {
            num_graphs = binfo->contextBinaryInfoV3.numGraphs;
            graphs = binfo->contextBinaryInfoV3.graphs;
        }

        Qnn_ContextHandle_t shared_ctx = NULL;
        Qnn_ErrorHandle_t crc = QNN_COMMON_ERROR_GENERAL;
        if (!is_gpu) {
            QnnHtpContext_CustomConfig_t c_init = QNN_HTP_CONTEXT_CUSTOM_CONFIG_INIT;
            c_init.option = QNN_HTP_CONTEXT_CONFIG_OPTION_INIT_ACCELERATION;
            c_init.initAcceleration = true;
            QnnHtpContext_CustomConfig_t c_pwl = QNN_HTP_CONTEXT_CUSTOM_CONFIG_INIT;
            c_pwl.option = QNN_HTP_CONTEXT_CONFIG_OPTION_PARALLEL_WEIGHT_LOADING;
            c_pwl.parallelWeightLoading.mode = QNN_HTP_PARALLEL_WEIGHT_LOADING_MODE_ON;
            c_pwl.parallelWeightLoading.thresholdInMbOverride = 0;
            QnnContext_Config_t qcfg0 = QNN_CONTEXT_CONFIG_INIT;
            qcfg0.option = QNN_CONTEXT_CONFIG_OPTION_CUSTOM;
            qcfg0.customConfig = &c_init;
            QnnContext_Config_t qcfg1 = QNN_CONTEXT_CONFIG_INIT;
            qcfg1.option = QNN_CONTEXT_CONFIG_OPTION_CUSTOM;
            qcfg1.customConfig = &c_pwl;
            const QnnContext_Config_t *qcfgs[] = { &qcfg0, &qcfg1, NULL };
            crc = qnn->contextCreateFromBinary(backend, device, qcfgs, bin, (uint64_t)sz, &shared_ctx, NULL);
            if (crc != QNN_SUCCESS) {
                const QnnContext_Config_t *qcfgs_init[] = { &qcfg0, NULL };
                crc = qnn->contextCreateFromBinary(backend, device, qcfgs_init, bin, (uint64_t)sz, &shared_ctx, NULL);
            }
        }
        if (crc != QNN_SUCCESS) {
            crc = qnn->contextCreateFromBinary(backend, device, NULL, bin, (uint64_t)sz, &shared_ctx, NULL);
        }
        if (crc != QNN_SUCCESS) {
            fprintf(stderr, "contextCreateFromBinary failed for %s\n", argv[f + 1]); return 10;
        }

        for (uint32_t g = 0; g < num_graphs; g++) {
            if (num_models >= MAX_MODELS) {
                fprintf(stderr, "Exceeded MAX_MODELS (%d)\n", MAX_MODELS); return 10;
            }
            int m = num_models++;
            const QnnSystemContext_GraphInfo_t *ginfo = &graphs[g];
            const char *gname = NULL;
            uint32_t nin = 0, nout = 0;
            Qnn_Tensor_t *gin = NULL, *gout = NULL;
            if (ginfo->version == QNN_SYSTEM_CONTEXT_GRAPH_INFO_VERSION_1) {
                gname = ginfo->graphInfoV1.graphName;
                nin = ginfo->graphInfoV1.numGraphInputs;
                gin = ginfo->graphInfoV1.graphInputs;
                nout = ginfo->graphInfoV1.numGraphOutputs;
                gout = ginfo->graphInfoV1.graphOutputs;
            } else if (ginfo->version == QNN_SYSTEM_CONTEXT_GRAPH_INFO_VERSION_2) {
                gname = ginfo->graphInfoV2.graphName;
                nin = ginfo->graphInfoV2.numGraphInputs;
                gin = ginfo->graphInfoV2.graphInputs;
                nout = ginfo->graphInfoV2.numGraphOutputs;
                gout = ginfo->graphInfoV2.graphOutputs;
            } else {
                gname = ginfo->graphInfoV3.graphName;
                nin = ginfo->graphInfoV3.numGraphInputs;
                gin = ginfo->graphInfoV3.graphInputs;
                nout = ginfo->graphInfoV3.numGraphOutputs;
                gout = ginfo->graphInfoV3.graphOutputs;
            }

            models[m].ctx = shared_ctx;
            models[m].owns_ctx = (g == 0) ? 1 : 0;
            snprintf(models[m].graph_name, sizeof(models[m].graph_name), "%s", gname);
            models[m].num_in = nin;
            models[m].num_out = nout;
            for (uint32_t i = 0; i < nin; i++) init_tensor_buf(&models[m].ins[i], &gin[i], &models[m].q_ins[i]);
            for (uint32_t i = 0; i < nout; i++) init_tensor_buf(&models[m].outs[i], &gout[i], &models[m].q_outs[i]);

            if (qnn->graphRetrieve(shared_ctx, gname, &models[m].graph) != QNN_SUCCESS) {
                fprintf(stderr, "graphRetrieve failed for %s\n", gname); return 11;
            }
            if (!is_gpu) register_model_rpcmem(qnn, &models[m], m);
            fprintf(stderr, "LOADED[%d] %s (file=%d g=%u/%u) in=%.0fms inputs=%u outputs=%u\n",
                    m, gname, f, g + 1, num_graphs, now_ms() - t0, nin, nout);
            for (uint32_t i = 0; i < nin; i++) {
                fprintf(stderr, "  IN[%u] %s elems=%zu dtype=0x%x scale=%g off=%d\n",
                        i, models[m].ins[i].name, models[m].ins[i].num_elems,
                        models[m].ins[i].dtype, models[m].ins[i].scale, models[m].ins[i].offset);
            }
            for (uint32_t i = 0; i < nout; i++) {
                fprintf(stderr, "  OUT[%u] %s elems=%zu dtype=0x%x scale=%g off=%d\n",
                        i, models[m].outs[i].name, models[m].outs[i].num_elems,
                        models[m].outs[i].dtype, models[m].outs[i].scale, models[m].outs[i].offset);
            }
        }
        qsys->systemContextFree(sctx);
        munmap(bin, sz);
    }

    size_t shm_total = 0;
    int shm_fd = -1;
    uint8_t *shm_base = NULL;
    const char *shm_path = getenv("QNN_SHM_PATH");
    if (shm_path && shm_path[0]) {
        for (int m = 0; m < num_models; m++) {
            for (uint32_t i = 0; i < models[m].num_in; i++) {
                if (needs_shm_tensor(models[m].ins[i].name, 0)) {
                    shm_total = (shm_total + 63u) & ~(size_t)63u;
                    models[m].ins[i].shm_off = shm_total;
                    shm_total += models[m].ins[i].num_elems * sizeof(float);
                } else {
                    models[m].ins[i].shm_off = (size_t)-1;
                }
            }
            for (uint32_t i = 0; i < models[m].num_out; i++) {
                if (needs_shm_tensor(models[m].outs[i].name, 1)) {
                    shm_total = (shm_total + 63u) & ~(size_t)63u;
                    models[m].outs[i].shm_off = shm_total;
                    shm_total += models[m].outs[i].num_elems * sizeof(float);
                } else {
                    models[m].outs[i].shm_off = (size_t)-1;
                }
            }
        }
        fprintf(stderr, "SLIM SHM allocated: %.2f MB\n", shm_total / (1024.0 * 1024.0));
        if (shm_total == 0) shm_total = 4096;
        shm_fd = open(shm_path, O_RDWR | O_CREAT | O_TRUNC, 0600);
        if (shm_fd < 0 || ftruncate(shm_fd, (off_t)shm_total) != 0) {
            fprintf(stderr, "SHM open/ftruncate failed for %s\n", shm_path);
            return 12;
        }
        shm_base = (uint8_t *)mmap(NULL, shm_total, PROT_READ | PROT_WRITE, MAP_SHARED, shm_fd, 0);
        if (shm_base == MAP_FAILED) {
            fprintf(stderr, "SHM mmap failed for %s\n", shm_path);
            return 13;
        }
        printf("READY SHM %zu", shm_total);
        for (int m = 0; m < num_models; m++) {
            printf(" %s@", models[m].graph_name);
            for (uint32_t i = 0; i < models[m].num_in; i++) {
                if (models[m].ins[i].shm_off == (size_t)-1) {
                    printf("%s%s=-1:%zu", i ? "," : "", models[m].ins[i].name, models[m].ins[i].num_elems);
                } else {
                    printf("%s%s=%zu:%zu", i ? "," : "", models[m].ins[i].name, models[m].ins[i].shm_off, models[m].ins[i].num_elems);
                }
            }
            printf("|");
            for (uint32_t i = 0; i < models[m].num_out; i++) {
                if (models[m].outs[i].shm_off == (size_t)-1) {
                    printf("%s%s=-1:%zu", i ? "," : "", models[m].outs[i].name, models[m].outs[i].num_elems);
                } else {
                    printf("%s%s=%zu:%zu", i ? "," : "", models[m].outs[i].name, models[m].outs[i].shm_off, models[m].outs[i].num_elems);
                }
            }
        }
        printf("\n");
    } else {
        printf("READY\n");
    }
    fflush(stdout);

    const uint16_t *dec_embed_fp16 = NULL;
    size_t dec_embed_sz = 0;
    const float *dec_rope_cos = NULL;
    size_t dec_cos_sz = 0;
    const float *dec_rope_sin = NULL;
    size_t dec_sin_sz = 0;

    char line[4096];
    while (fgets(line, sizeof(line), stdin)) {
        size_t len = strlen(line);
        while (len > 0 && (line[len - 1] == '\n' || line[len - 1] == '\r')) line[--len] = 0;
        if (len == 0) continue;
        if (strcmp(line, "QUIT") == 0) break;
        if (strncmp(line, "LOAD_DEC_ASSETS ", 16) == 0) {
            char *toks[4]; int nt = 0;
            char *p = strtok(line + 16, " ");
            while (p && nt < 4) { toks[nt++] = p; p = strtok(NULL, " "); }
            if (nt < 3) { printf("ERR bad asset args\n"); fflush(stdout); continue; }
            if (dec_embed_fp16) { munmap((void *)dec_embed_fp16, dec_embed_sz); dec_embed_fp16 = NULL; }
            if (dec_rope_cos) { munmap((void *)dec_rope_cos, dec_cos_sz); dec_rope_cos = NULL; }
            if (dec_rope_sin) { munmap((void *)dec_rope_sin, dec_sin_sz); dec_rope_sin = NULL; }
            dec_embed_fp16 = (const uint16_t *)mmap_ro_file(toks[0], &dec_embed_sz);
            dec_rope_cos = (const float *)mmap_ro_file(toks[1], &dec_cos_sz);
            dec_rope_sin = (const float *)mmap_ro_file(toks[2], &dec_sin_sz);
            if (!dec_embed_fp16 || !dec_rope_cos || !dec_rope_sin) {
                printf("ERR mmap assets failed\n"); fflush(stdout); continue;
            }
            printf("OK 0.00\n");
            fflush(stdout);
            continue;
        }
        if (strncmp(line, "DECODE_LOOP ", 12) == 0) {
            if (!dec_embed_fp16 || !dec_rope_cos || !dec_rope_sin) {
                printf("ERR no dec assets\n"); fflush(stdout); continue;
            }
            char *ep = NULL;
            int idx = (int)strtol(line + 12, &ep, 10);
            int next_tok = (int)strtol(ep, &ep, 10);
            int max_tok = (int)strtol(ep, &ep, 10);
            int eos_id = (int)strtol(ep, &ep, 10);
            int n_layers = (int)strtol(ep, &ep, 10);
            int cur_len = (int)strtol(ep, &ep, 10);
            if (idx < 0 || idx >= num_models || max_tok <= 0 || max_tok > 256 || n_layers <= 0 || n_layers > 16) {
                printf("ERR bad decode_loop args\n"); fflush(stdout); continue;
            }
            LoadedModel *lm = &models[idx];
            int i_emb = find_in_idx(lm, "input_embed");
            int i_cos = find_in_idx(lm, "cos");
            int i_sin = find_in_idx(lm, "sin");
            int i_sb  = find_in_idx(lm, "self_bias");
            int o_log = find_out_idx(lm, "logits");
            if (i_emb < 0 || i_cos < 0 || i_sin < 0 || i_sb < 0 || o_log < 0) {
                printf("ERR missing dec tensors\n"); fflush(stdout); continue;
            }
            int nk_o[16], nv_o[16], pk_i[16], pv_i[16];
            char nm[64];
            for (int l = 0; l < n_layers; l++) {
                snprintf(nm, sizeof(nm), "new_k_%d", l); nk_o[l] = find_out_idx(lm, nm);
                snprintf(nm, sizeof(nm), "new_v_%d", l); nv_o[l] = find_out_idx(lm, nm);
                snprintf(nm, sizeof(nm), "past_k_%d", l); pk_i[l] = find_in_idx(lm, nm);
                snprintf(nm, sizeof(nm), "past_v_%d", l); pv_i[l] = find_in_idx(lm, nm);
            }
            TensorBuf *tb_emb = &lm->ins[i_emb];
            TensorBuf *tb_cos = &lm->ins[i_cos];
            TensorBuf *tb_sin = &lm->ins[i_sin];
            TensorBuf *tb_sb  = &lm->ins[i_sb];
            TensorBuf *tb_log = &lm->outs[o_log];
            float sb_f32[257];
            for (int j = 0; j < 256; j++) sb_f32[j] = (j < cur_len) ? 0.0f : -10000.0f;
            sb_f32[256] = 0.0f;
            load_f32_from_ptr(sb_f32, tb_sb);
            float zero_val = 0.0f;

            int out_toks[256];
            int n_gen = 0, n_steps = 0;
            double dt_steps = 0.0;
            int exec_err = 0;
            Qnn_ErrorHandle_t last_rc = QNN_SUCCESS;

            while (next_tok != eos_id && n_gen < max_tok && cur_len < 256) {
                out_toks[n_gen++] = next_tok;

                const uint16_t *e_row = dec_embed_fp16 + (size_t)next_tok * 1024u;
                if (tb_emb->dtype == QNN_DATATYPE_FLOAT_16) {
                    memcpy(tb_emb->buf, e_row, 1024u * 2u);
                } else if (tb_emb->dtype == QNN_DATATYPE_UFIXED_POINT_16) {
                    float inv_s = (tb_emb->scale != 0.0f) ? (1.0f / tb_emb->scale) : 1.0f;
                    f16_to_ufixed16_neon(e_row, (uint16_t *)tb_emb->buf, 1024u, inv_s, tb_emb->offset);
                } else {
                    float e_f32[1024];
                    for (size_t k = 0; k < 1024u; k++) e_f32[k] = f16_to_f32(e_row[k]);
                    load_f32_from_ptr(e_f32, tb_emb);
                }
                load_f32_from_ptr(dec_rope_cos + (size_t)cur_len * 128u, tb_cos);
                load_f32_from_ptr(dec_rope_sin + (size_t)cur_len * 128u, tb_sin);
                load_f32_slice(&zero_val, tb_sb, (size_t)(cur_len - 1), 1u);

                double t0 = now_ms();
                last_rc = qnn->graphExecute(lm->graph, lm->q_ins, lm->num_in, lm->q_outs, lm->num_out, NULL, NULL);
                dt_steps += (now_ms() - t0);
                if (last_rc != QNN_SUCCESS) { exec_err = 1; break; }

                for (int l = 0; l < n_layers; l++) {
                    if (nk_o[l] >= 0 && pk_i[l] >= 0) {
                        for (int h = 0; h < 4; h++) {
                            copy_tensor_slice(&lm->outs[nk_o[l]], (size_t)h * 128u,
                                              &lm->ins[pk_i[l]], ((size_t)h * 256u + (size_t)cur_len) * 128u, 128u);
                        }
                    }
                    if (nv_o[l] >= 0 && pv_i[l] >= 0) {
                        for (int h = 0; h < 4; h++) {
                            copy_tensor_slice(&lm->outs[nv_o[l]], (size_t)h * 128u,
                                              &lm->ins[pv_i[l]], ((size_t)h * 256u + (size_t)cur_len) * 128u, 128u);
                        }
                    }
                }
                next_tok = argmax_tensor(tb_log);
                n_steps++;
                cur_len++;
            }
            if (exec_err) {
                printf("ERR graphExecute=%lu\n", (unsigned long)last_rc);
            } else {
                printf("OK %.2f %d", dt_steps, n_steps);
                for (int k = 0; k < n_gen; k++) printf(" %d", out_toks[k]);
                printf("\n");
            }
            fflush(stdout);
            continue;
        }
        if (strncmp(line, "LOAD_IN ", 8) == 0) {
            if (!shm_base) { printf("ERR no shm\n"); fflush(stdout); continue; }
            int idx = -1;
            unsigned long long in_mask = ~0ULL;
            char *ep = NULL; idx = (int)strtol(line + 8, &ep, 10); if (ep && *ep) in_mask = strtoull(ep, NULL, 16);
            if (idx < 0 || idx >= num_models) { printf("ERR bad idx\n"); fflush(stdout); continue; }
            LoadedModel *lm = &models[idx];
            for (uint32_t i = 0; i < lm->num_in; i++) {
                if (i < 64 && !((in_mask >> i) & 1ULL)) continue;
                if (lm->ins[i].shm_off == (size_t)-1) continue;
                const float *src = (const float *)(shm_base + lm->ins[i].shm_off);
                load_f32_from_ptr(src, &lm->ins[i]);
            }
            printf("OK 0.00\n");
            fflush(stdout);
            continue;
        }
        if (strncmp(line, "COPY_TENSOR ", 12) == 0) {
            char *toks[6]; int nt = 0;
            char *p = strtok(line + 12, " ");
            while (p && nt < 6) { toks[nt++] = p; p = strtok(NULL, " "); }
            if (nt < 4) { printf("ERR bad copy_tensor args\n"); fflush(stdout); continue; }
            int sm = atoi(toks[0]), dm = atoi(toks[2]);
            if (sm < 0 || sm >= num_models || dm < 0 || dm >= num_models) {
                printf("ERR bad idx\n"); fflush(stdout); continue;
            }
            int oi = find_out_idx(&models[sm], toks[1]);
            int ii = find_in_idx(&models[dm], toks[3]);
            if (oi < 0 || ii < 0) { printf("ERR tensor not found\n"); fflush(stdout); continue; }
            TensorBuf *stb = &models[sm].outs[oi];
            TensorBuf *dtb = &models[dm].ins[ii];
            size_t cnt = stb->num_elems < dtb->num_elems ? stb->num_elems : dtb->num_elems;
            copy_tensor_slice(stb, 0, dtb, 0, cnt);
            printf("OK 0.00\n");
            fflush(stdout);
            continue;
        }
        if (strncmp(line, "COPY_CROSS ", 11) == 0) {
            int enc_m = -1, pre_m = -1, stp_m = -1, t_enc = 0, n_layers = 0;
            char *ep = NULL;
            enc_m = (int)strtol(line + 11, &ep, 10);
            pre_m = (int)strtol(ep, &ep, 10);
            stp_m = (int)strtol(ep, &ep, 10);
            t_enc = (int)strtol(ep, &ep, 10);
            n_layers = (int)strtol(ep, &ep, 10);
            if (enc_m < 0 || enc_m >= num_models || pre_m < 0 || pre_m >= num_models ||
                stp_m < 0 || stp_m >= num_models || t_enc <= 0 || t_enc > 438 || n_layers <= 0) {
                printf("ERR bad copy_cross args\n"); fflush(stdout); continue;
            }
            LoadedModel *lenc = &models[enc_m];
            LoadedModel *lpre = &models[pre_m];
            LoadedModel *lstp = &models[stp_m];
            char cname[64];
            const char kvch[2] = "kv";
            for (int l = 0; l < n_layers; l++) {
                for (int kv = 0; kv < 2; kv++) {
                    snprintf(cname, sizeof(cname), "cross_%c_%d", kvch[kv], l);
                    int oi = find_out_idx(lenc, cname);
                    int ip = find_in_idx(lpre, cname);
                    int is = find_in_idx(lstp, cname);
                    if (oi < 0 || ip < 0 || is < 0) continue;
                    TensorBuf *stb = &lenc->outs[oi];
                    TensorBuf *dp = &lpre->ins[ip];
                    TensorBuf *ds = &lstp->ins[is];
                    if (t_enc == 438) {
                        copy_tensor_slice(stb, 0, dp, 0, stb->num_elems);
                    } else {
                        zero_tensor_buf(dp);
                        for (int h = 0; h < 8; h++) {
                            copy_tensor_slice(stb, (size_t)h * (size_t)t_enc * 128u,
                                              dp, (size_t)h * 438u * 128u, (size_t)t_enc * 128u);
                        }
                    }
                    if (tensors_same_layout(dp, ds) && dp->byte_size == ds->byte_size) {
                        memcpy(ds->buf, dp->buf, dp->byte_size);
                    } else if (t_enc == 438) {
                        copy_tensor_slice(stb, 0, ds, 0, stb->num_elems);
                    } else {
                        zero_tensor_buf(ds);
                        for (int h = 0; h < 8; h++) {
                            copy_tensor_slice(stb, (size_t)h * (size_t)t_enc * 128u,
                                              ds, (size_t)h * 438u * 128u, (size_t)t_enc * 128u);
                        }
                    }
                }
            }
            printf("OK 0.00\n");
            fflush(stdout);
            continue;
        }
        if (strncmp(line, "KV_INIT ", 8) == 0) {
            int pre_idx = -1, stp_idx = -1, n_layers = 0, seq_len = 6;
            char *ep = NULL; pre_idx = (int)strtol(line + 8, &ep, 10); stp_idx = (int)strtol(ep, &ep, 10); n_layers = (int)strtol(ep, &ep, 10); seq_len = (int)strtol(ep, &ep, 10);
            if (pre_idx < 0 || pre_idx >= num_models || stp_idx < 0 || stp_idx >= num_models || seq_len <= 0 || seq_len > 32) {
                printf("ERR bad kv_init args\n"); fflush(stdout); continue;
            }
            LoadedModel *lpre = &models[pre_idx];
            LoadedModel *lstp = &models[stp_idx];
            float tmp[32 * 128];
            char sname[64], pname[64];
            const char kvch[2] = "kv";
            for (int l = 0; l < n_layers; l++) {
                for (int kv = 0; kv < 2; kv++) {
                    char c = kvch[kv];
                    snprintf(sname, sizeof(sname), "self_%c_%d", c, l);
                    snprintf(pname, sizeof(pname), "past_%c_%d", c, l);
                    int oi = find_out_idx(lpre, sname);
                    int ii = find_in_idx(lstp, pname);
                    if (oi < 0 || ii < 0) continue;
                    zero_tensor_buf(&lstp->ins[ii]);
                    for (int h = 0; h < 4; h++) {
                        save_tensor_slice(tmp, &lpre->outs[oi], (size_t)h * (size_t)seq_len * 128u, (size_t)seq_len * 128u);
                        load_f32_slice(tmp, &lstp->ins[ii], (size_t)h * 256u * 128u, (size_t)seq_len * 128u);
                    }
                }
            }
            printf("OK 0.00\n");
            fflush(stdout);
            continue;
        }
        if (strncmp(line, "DEC_STEP ", 9) == 0) {
            if (!shm_base) { printf("ERR no shm\n"); fflush(stdout); continue; }
            int idx = -1, cur_len = 0, n_layers = 0;
            unsigned long long in_mask = ~0ULL;
            char *ep = NULL; idx = (int)strtol(line + 9, &ep, 10); in_mask = strtoull(ep, &ep, 16); cur_len = (int)strtol(ep, &ep, 10); n_layers = (int)strtol(ep, &ep, 10);
            if (idx < 0 || idx >= num_models) { printf("ERR bad idx\n"); fflush(stdout); continue; }
            LoadedModel *lm = &models[idx];
            for (uint32_t i = 0; i < lm->num_in; i++) {
                if (i < 64 && !((in_mask >> i) & 1ULL)) continue;
                if (lm->ins[i].shm_off == (size_t)-1) continue;
                const float *src = (const float *)(shm_base + lm->ins[i].shm_off);
                load_f32_from_ptr(src, &lm->ins[i]);
            }
            double t0 = now_ms();
            Qnn_ErrorHandle_t rc = qnn->graphExecute(lm->graph, lm->q_ins, lm->num_in, lm->q_outs, lm->num_out, NULL, NULL);
            double dt = now_ms() - t0;
            if (rc != QNN_SUCCESS) {
                printf("ERR graphExecute=%lu\n", (unsigned long)rc);
                fflush(stdout);
                continue;
            }
            if (cur_len >= 0 && cur_len < 256) {
                float tmp[128];
                char nname[64], pname[64];
                const char kvch[2] = "kv";
                for (int l = 0; l < n_layers; l++) {
                    for (int kv = 0; kv < 2; kv++) {
                        char c = kvch[kv];
                        snprintf(nname, sizeof(nname), "new_%c_%d", c, l);
                        snprintf(pname, sizeof(pname), "past_%c_%d", c, l);
                        int oi = find_out_idx(lm, nname);
                        int ii = find_in_idx(lm, pname);
                        if (oi < 0 || ii < 0) continue;
                        for (int h = 0; h < 4; h++) {
                            save_tensor_slice(tmp, &lm->outs[oi], (size_t)h * 128u, 128u);
                            load_f32_slice(tmp, &lm->ins[ii], ((size_t)h * 256u + (size_t)cur_len) * 128u, 128u);
                        }
                    }
                }
            }
            int log_i = find_out_idx(lm, "logits");
            int next_tok = (log_i >= 0) ? argmax_tensor(&lm->outs[log_i]) : -1;
            printf("OK %.2f %d\n", dt, next_tok);
            fflush(stdout);
            continue;
        }
        if (strncmp(line, "RUNM ", 5) == 0) {
            if (!shm_base) { printf("ERR no shm\n"); fflush(stdout); continue; }
            int idx = -1;
            unsigned long long in_mask = ~0ULL;
            unsigned long long out_mask = ~0ULL;
            char *ep = NULL; idx = (int)strtol(line + 5, &ep, 10); if (ep) { while (*ep == 32) ep++; if (*ep) { in_mask = strtoull(ep, &ep, 16); while (*ep == 32) ep++; if (*ep) out_mask = strtoull(ep, NULL, 16); } }
            if (idx < 0 || idx >= num_models) { printf("ERR bad idx\n"); fflush(stdout); continue; }
            LoadedModel *lm = &models[idx];
            for (uint32_t i = 0; i < lm->num_in; i++) {
                if (i < 64 && !((in_mask >> i) & 1ULL)) continue;
                if (lm->ins[i].shm_off == (size_t)-1) continue;
                const float *src = (const float *)(shm_base + lm->ins[i].shm_off);
                load_f32_from_ptr(src, &lm->ins[i]);
            }
            double t0 = now_ms();
            Qnn_ErrorHandle_t rc = qnn->graphExecute(lm->graph, lm->q_ins, lm->num_in, lm->q_outs, lm->num_out, NULL, NULL);
            double dt = now_ms() - t0;
            if (rc != QNN_SUCCESS) {
                printf("ERR graphExecute=%lu\n", (unsigned long)rc);
                fflush(stdout);
                continue;
            }
            for (uint32_t i = 0; i < lm->num_out; i++) {
                if (i < 64 && !((out_mask >> i) & 1ULL)) continue;
                if (lm->outs[i].shm_off == (size_t)-1) continue;
                float *dst = (float *)(shm_base + lm->outs[i].shm_off);
                save_tensor_to_ptr(dst, &lm->outs[i]);
            }
            printf("OK %.2f\n", dt);
            fflush(stdout);
            continue;
        }
        if (strncmp(line, "RUN ", 4) == 0) {
            char *toks[32];
            int nt = 0;
            char *p = strtok(line + 4, " ");
            while (p && nt < 32) { toks[nt++] = p; p = strtok(NULL, " "); }
            if (nt < 3) { printf("ERR bad args\n"); fflush(stdout); continue; }
            int idx = atoi(toks[0]);
            if (idx < 0 || idx >= num_models) { printf("ERR bad idx\n"); fflush(stdout); continue; }
            LoadedModel *lm = &models[idx];
            if ((uint32_t)(nt - 2) != lm->num_in) {
                printf("ERR expected %u inputs + 1 out, got %d\n", lm->num_in, nt - 1);
                fflush(stdout);
                continue;
            }
            int ok = 1;
            for (uint32_t i = 0; i < lm->num_in; i++) {
                if (load_f32_into_tensor(toks[1 + i], &lm->ins[i]) != 0) { ok = 0; break; }
            }
            if (!ok) { printf("ERR input load\n"); fflush(stdout); continue; }
            double t0 = now_ms();
            Qnn_ErrorHandle_t rc = qnn->graphExecute(lm->graph, lm->q_ins, lm->num_in, lm->q_outs, lm->num_out, NULL, NULL);
            double dt = now_ms() - t0;
            if (rc != QNN_SUCCESS) {
                printf("ERR graphExecute=%lu\n", (unsigned long)rc);
                fflush(stdout);
                continue;
            }
            if (save_tensor_as_f32(toks[1 + lm->num_in], &lm->outs[0]) != 0) {
                printf("ERR output save\n"); fflush(stdout); continue;
            }
            printf("OK %.2f\n", dt);
            fflush(stdout);
        }
    }

    if (dec_embed_fp16) munmap((void *)dec_embed_fp16, dec_embed_sz);
    if (dec_rope_cos) munmap((void *)dec_rope_cos, dec_cos_sz);
    if (dec_rope_sin) munmap((void *)dec_rope_sin, dec_sin_sz);
    if (shm_base && shm_base != MAP_FAILED) munmap(shm_base, shm_total);
    if (shm_fd >= 0) close(shm_fd);
    for (int m = 0; m < num_models; m++) {
        unregister_model_rpcmem(qnn, &models[m]);
        if (models[m].ctx && models[m].owns_ctx) qnn->contextFree(models[m].ctx, NULL);
    }
    if (device && qnn->deviceFree) qnn->deviceFree(device);
    if (backend) qnn->backendFree(backend);
    return 0;
}

__asm__(
    ".global _start\n"
    "_start:\n"
    "  mov x0, sp\n"
    "  mov x1, #0\n"
    "  adrp x2, main\n"
    "  add x2, x2, :lo12:main\n"
    "  adrp x3, _qnn_dummy_structors\n"
    "  add x3, x3, :lo12:_qnn_dummy_structors\n"
    "  b __libc_init\n"
    ".data\n"
    "_qnn_dummy_structors: .quad 0, 0, 0, 0\n"
);
