#include <stddef.h>
#include <stdint.h>
#include <stdlib.h>
#include <string.h>
#include <dlfcn.h>
#include <pthread.h>
#include <sys/resource.h>

// Bounded-memory allocator for PNG + JPEG decoding via stb_image.h.
// Prevents decompression bombs from exhausting host RAM on DGX Spark / macOS.
static _Thread_local size_t g_budget = 0;

static void *bounded_malloc(size_t size) {
    if (size > g_budget) return NULL;
    g_budget -= size;
    return malloc(size);
}

static void *bounded_realloc_sized(void *ptr, size_t oldsz, size_t newsz) {
    if (!ptr) return bounded_malloc(newsz);
    if (newsz == 0) {
        free(ptr);
        return NULL;
    }
    if (newsz > oldsz) {
        size_t delta = newsz - oldsz;
        if (delta > g_budget) return NULL;
        g_budget -= delta;
    }
    return realloc(ptr, newsz);
}

static void bounded_free(void *ptr) {
    free(ptr);
}

#define STBI_MALLOC(sz)                  bounded_malloc(sz)
#define STBI_REALLOC_SIZED(p, old, nw)   bounded_realloc_sized((p), (old), (nw))
#define STBI_FREE(p)                     bounded_free(p)
#define STBI_ONLY_JPEG
#define STBI_ONLY_PNG
#define STBI_NO_SIMD
#define STBI_NO_STDIO
#define STBI_NO_HDR
#define STBI_NO_LINEAR
#define STB_IMAGE_STATIC
#define STB_IMAGE_IMPLEMENTATION
#include "vendor/stb_image.h"

int ds41_img_info(const unsigned char *data, int len, int *w, int *h, size_t budget) {
    if (!data || len <= 0 || !w || !h) return 0;
    g_budget = budget;
    int comp = 0;
    return stbi_info_from_memory(data, len, w, h, &comp);
}

int ds41_img_decode_rgb(
    const unsigned char *data,
    int len,
    unsigned char *dst_rgb,
    int expected_w,
    int expected_h,
    size_t budget
) {
    if (!data || len <= 0 || !dst_rgb || expected_w <= 0 || expected_h <= 0) return 0;
    g_budget = budget;
    int w = 0, h = 0, comp = 0;
    unsigned char *pixels = stbi_load_from_memory(data, len, &w, &h, &comp, 3);
    if (!pixels) return 0;
    if (w != expected_w || h != expected_h) {
        stbi_image_free(pixels);
        return 0;
    }
    const size_t nbytes = (size_t)w * (size_t)h * 3u;
    memcpy(dst_rgb, pixels, nbytes);
    stbi_image_free(pixels);
    return 1;
}

// libwebp.so.7, decoder ABI 2.9. No headers or library needed at build time.
typedef struct WebPBitstreamFeatures {
    int width, height, has_alpha, has_animation, format;
    uint32_t pad[5];
} WebPBitstreamFeatures;
_Static_assert(sizeof(WebPBitstreamFeatures) == 40, "WebPBitstreamFeatures");
_Static_assert(offsetof(WebPBitstreamFeatures, has_animation) == 12, "WebP animation flag");

typedef enum VP8StatusCode {
    VP8_STATUS_OK, VP8_STATUS_OUT_OF_MEMORY, VP8_STATUS_INVALID_PARAM, VP8_STATUS_BITSTREAM_ERROR,
    VP8_STATUS_UNSUPPORTED_FEATURE, VP8_STATUS_SUSPENDED, VP8_STATUS_USER_ABORT, VP8_STATUS_NOT_ENOUGH_DATA
} VP8StatusCode;
_Static_assert(sizeof(VP8StatusCode) == 4, "VP8StatusCode");
static VP8StatusCode (*webp_features)(const uint8_t *, size_t, WebPBitstreamFeatures *, int);
static uint8_t *(*webp_rgb)(const uint8_t *, size_t, uint8_t *, size_t, int);
static pthread_once_t webp_once = PTHREAD_ONCE_INIT;

static void load_webp(void) {
#ifdef __APPLE__
    const char *name = "libwebp.7.dylib";
#else
    const char *name = "libwebp.so.7";
#endif
    void *lib = dlopen(name, RTLD_NOW | RTLD_LOCAL);
    if (!lib) return;
    // Keep the handle open for the life of the process.
    webp_features = dlsym(lib, "WebPGetFeaturesInternal");
    webp_rgb = dlsym(lib, "WebPDecodeRGBInto");
}

int ds41_webp_available(void) {
    pthread_once(&webp_once, load_webp);
    return webp_features && webp_rgb;
}

// Only the decoder process gives the file to libwebp. Limit it first.
int ds41_webp_limit(size_t budget) {
    struct rlimit limit;
    if (getrlimit(RLIMIT_AS, &limit)) return 0;
    if (limit.rlim_cur > budget) limit.rlim_cur = budget;
    limit.rlim_max = limit.rlim_cur;
    return setrlimit(RLIMIT_AS, &limit) == 0;
}

int ds41_webp_check(const uint8_t *data, size_t len, int w, int h) {
    if (!ds41_webp_available()) return -1;
    WebPBitstreamFeatures f = {0};
    VP8StatusCode rc = webp_features(data, len, &f, 0x0209);
    if (rc == VP8_STATUS_INVALID_PARAM) return -1; // incompatible decoder ABI
    return rc == VP8_STATUS_OK && !f.has_animation && f.width == w && f.height == h;
}

int ds41_webp_rgb(const uint8_t *data, size_t len, uint8_t *dst, size_t bytes, int stride) {
    // As for PNG, drop alpha and keep the RGB values even for transparent pixels.
    return webp_rgb && webp_rgb(data, len, dst, bytes, stride) == dst;
}
