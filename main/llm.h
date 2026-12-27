#ifndef LLM_H
#define LLM_H
#define MAX_LAYERS 12
#define MAGIC 0x004C444C  // "LDL\0"
#define FORMAT_VERSION 1
#define HEADER_BYTES 60
#define GROUP 128

#include <stdint.h>
#include <stddef.h>
#include <stdlib.h>
#include <stdio.h>
#include <string.h>
#include <math.h>
#ifdef ESP_PLATFORM
#include "esp_heap_caps.h"
#include "freertos/FreeRTOS.h"
#include "freertos/task.h"
#include "esp_timer.h"
#include <inttypes.h>
#endif

typedef struct {
   int vocab_size;  // nn.Embedding(vocab_size, embed)
   int hidden_size; // (B, T, C) C = embed
   int num_hidden_layers; // 12 in our case
   int intermediate_size; // the ffn dim, 1280
   int max_position_embeddings; // 4096 (same as vocab_size)
   int group_size; // 128
   float rope_theta; // 50000
   int num_attn_heads; // 10
   int num_key_value_heads; // 2
   int head_dim; // 32

} Config;

typedef struct {
   const uint8_t *data;
   const uint16_t *scales;
   int rows, cols, group, n_groups;

   const int8_t *wei;
   const float *scalef32;
} Tensor;

typedef struct {
   const uint16_t *data;
   int rows, cols;
} FPTensor;

typedef struct {
   Tensor q_proj;
   Tensor k_proj;
   Tensor v_proj;
   Tensor o_proj;

   Tensor gate_proj;
   Tensor up_proj;
   Tensor down_proj;

   FPTensor input_layernorm;
   FPTensor post_attn_ln;
} DecoderLayer;

typedef struct {
   Config cfg;
   Tensor embed_tokens;
   DecoderLayer layers[MAX_LAYERS];
   FPTensor ln;
   Tensor lm_head;
} Model;


typedef struct {
   const uint8_t *ptr;
   size_t remaining;
} Reader;

typedef struct {
   float *x;
   float *q;
   float *k;
   float *v;
   float *scores;
   float *gate_proj;
   float *up_proj;

   float *tmp;
   float *vocab_out;

   float *kcache;
   float *vcache;

   int max_tokens;
} Scratch;

static int bind_qt_psram(Reader *r, Tensor *t, int rows, int cols, int group){
    size_t packed_bytes = (size_t)rows * ((cols + 1)/2);
    size_t scale_bytes = (size_t)rows * ((cols + group - 1)/group) * 2;
    uintptr_t data = ((uintptr_t)r->ptr + 4 + 15) & ~(uintptr_t)15; // here we could use uint32_t as well, uintptr_t is just an informative choice.
    size_t skip = data - (uintptr_t)r->ptr;

    uint8_t *psram_data = heap_caps_aligned_alloc(
        16, packed_bytes + scale_bytes,
        MALLOC_CAP_SPIRAM | MALLOC_CAP_8BIT
    );

    if (!psram_data) {
        printf("Failed to allocate PSRAM for tensor\n");
        return -1;
    }

    memcpy(psram_data, (const uint8_t *) data, packed_bytes + scale_bytes);
    t->data = psram_data;
    t->scales = (uint16_t *)(t->data + packed_bytes);
    t->rows = rows;
    t->cols = cols;
    t->group = group;
    t->n_groups = (cols + group - 1) / group;

    if (r->remaining < skip + packed_bytes + scale_bytes)
        return -1;
    
    r->ptr += skip + packed_bytes + scale_bytes;
    r->remaining -= skip + packed_bytes + scale_bytes;

    return 0;
}

static int bind_qt(Reader *r, Tensor *t, int rows, int cols, int group){
// t.data, t.scales, row/col/group/n_groups
// shift the reader's ptr, update remaining
   t->rows = rows;
   t->cols = cols;
   t->group = group;
   t->n_groups = (cols + group - 1) / group;

   int packed_bytes = rows*((cols + 1) / 2);
   int scale_bytes = rows*t->n_groups*2;

   uintptr_t data = ((uintptr_t)r->ptr + 4 + 15) & ~(uintptr_t)15; // here we could use uint32_t as well, uintptr_t is just an informative choice.
   size_t skip = data - (uintptr_t)r->ptr;
   if (r->remaining < (skip + packed_bytes + scale_bytes))
       return -1;

   t->data = (const uint8_t *)data; // or r->ptr + skip; so.. 4 bytes of GROUP_SIZE + Padding
   t->scales = (uint16_t *) (t->data + packed_bytes);
   configASSERT(((uint32_t)t->data & 15) == 0); // again could use uintptr_t
   
   t->wei = NULL;
   t->scalef32 = NULL;
  
   r->ptr += skip + packed_bytes + scale_bytes;
   r->remaining -= (skip + packed_bytes + scale_bytes);
  
   return 0;
};

static int bind_ft(Reader *r, FPTensor *t, int rows, int cols){
  
   t->rows = rows;
   t->cols = cols;
   t->data = (uint16_t *) r->ptr;

   int data_bytes = rows*cols*2;
   r->ptr += data_bytes;
   r->remaining -= data_bytes;
   return 0;
};

static int read4(Reader *r, void *dst){
   memcpy(dst, r->ptr, 4);
   r->ptr += 4;
   r->remaining -= 4;
   return 0;
}

static int load_lm(const uint8_t *data, Model *m, int size){
// Move reader through Header Bytes
// Populate Config
// Bind tensors

   // allot memory to model
   memset(m, 0, sizeof(*m));

   // init reader
   Reader r = {data, size};

   // Read binary headers
   uint32_t magic, version, header_bytes, flags;
   uint32_t vocab, out_vocab;
   if (read4(&r, &magic) ||
       read4(&r, &version) ||
       read4(&r, &header_bytes) ||
       read4(&r, &flags) ||
       read4(&r, &vocab) ||
       read4(&r, &out_vocab))
       return -1;

   if (header_bytes != HEADER_BYTES || magic != MAGIC || version != FORMAT_VERSION)
       return -1;

   Config *c = &m->cfg;

   c->vocab_size = vocab;

   uint32_t hidden_size, num_hidden_layers, num_attention_heads, head_dim;
   uint32_t intermediate_size, max_position_embeddings, num_key_value_heads, group;
   float rope_theta;

   if(read4(&r, &hidden_size) ||
      read4(&r, &num_hidden_layers) ||
      read4(&r, &num_attention_heads) ||
      read4(&r, &head_dim) ||
      read4(&r, &intermediate_size) ||
      read4(&r, &max_position_embeddings) ||
      read4(&r, &num_key_value_heads) ||
      read4(&r, &group) ||
      read4(&r, &rope_theta))
       return -1;

   c->hidden_size = hidden_size;
   c->num_hidden_layers = num_hidden_layers;
   c->num_attn_heads = num_attention_heads;
   c->head_dim = head_dim;
   c->intermediate_size = intermediate_size;
   c->max_position_embeddings = max_position_embeddings;
   c->num_key_value_heads = num_key_value_heads;
   c->group_size = group;
   c->rope_theta = rope_theta;

   int D = c->hidden_size;
   int V = c->vocab_size;
   int F = c->intermediate_size;
   int KV = c->num_key_value_heads * c->head_dim;

   if (bind_qt(&r, &m->embed_tokens, V, D, c->group_size))
       return -1;

   for (int i = 0; i < c->num_hidden_layers; i++){
       if (bind_qt_psram(&r, &m->layers[i].q_proj, D, D, c->group_size) ||
           bind_qt_psram(&r, &m->layers[i].k_proj, KV, D, c->group_size) ||
           bind_qt_psram(&r, &m->layers[i].v_proj, KV, D, c->group_size) ||

           bind_qt_psram(&r, &m->layers[i].o_proj, D, D, c->group_size) ||
           bind_qt(&r, &m->layers[i].gate_proj, F, D, c->group_size) ||
           bind_qt_psram(&r, &m->layers[i].up_proj, F, D, c->group_size) ||
           bind_qt_psram(&r, &m->layers[i].down_proj, D, F, c->group_size) ||
           bind_ft(&r, &m->layers[i].input_layernorm, D, 1) ||
           bind_ft(&r, &m->layers[i].post_attn_ln, D, 1))
           return -1;
   }

   if (bind_ft(&r, &m->ln, D, 1) ||
       bind_qt_psram(&r, &m->lm_head, V, D, c->group_size))
       return -1;

   return r.remaining == 0 ? 0 : -1;
}

typedef struct {
    int64_t total_dot_us;
    int64_t total_matvec_us;
} Profile;

extern void dot_int8_s3(const uint8_t *a, const int8_t *b, int n, const uint16_t *scale, float *result);

static float float16(const uint16_t *p, int i){
 // down stream code uses float16_to_float32.S instead of this function

   uint16_t h;
   memcpy(&h, p + i, 2);

    int sign = (h & 0x8000) << 16;
    int exponent = (h >> 10) & 31;
    int mantissa = h & 1023;

    uint32_t bits = sign | (exponent + 112) << 23 | mantissa << 13;
    float result;
    memcpy(&result, &bits, 4); // 4 bytes or sizeof(float)
    return result;

}

static struct {
    const Tensor *t;
    int8_t *qx;
    float *y;
    float int8_scale;
    int row_mid, row_end;
    Profile worker_profile;
    TaskHandle_t caller;
} job;

static void matvec_qt_rows(const Tensor *t, int8_t *qx, float *y, int row_start, int row_end, float int8_scale, Profile *profile) {
    // calculate time for unpacking and dot product separately
    const uint8_t *data = t->data;
    int cols = t->cols;
    int n_groups = t->n_groups;
    int group = t->group;
    
    for (int r = row_start; r < row_end; r++){
        float acc = 0.0f;
        const uint8_t *src = data + r*((cols + 1)/2);
        for (int g = 0; g < n_groups; g++){
            int start = g*group;
            int end = (g+1)*group;
            end = end > cols ? cols : end;
            int len = end - start;
            float res = 0.0f;
            dot_int8_s3(src + start/2, qx + start, len, t->scales + r*n_groups + g, &res);
            acc += res;
        }
        y[r] = acc / int8_scale;
    }
}

static TaskHandle_t worker_handle = NULL;

static void worker_task(void *arg) {
    while (1) {
        ulTaskNotifyTake(pdTRUE, portMAX_DELAY);
        matvec_qt_rows(job.t, job.qx, job.y, job.row_mid, job.row_end, job.int8_scale, &job.worker_profile);
        xTaskNotifyGive(job.caller);
    }
}

static void matvec_qt_int8(const Tensor *t, const float *x, float *y, int8_t *qx, Profile *profile) {

   int64_t start = esp_timer_get_time();
   int rows = t->rows;
   int cols = t->cols;

   float max_val = 0.0f;
   for (int i = 0; i < cols; i++){
        float a = fabsf(x[i]);
        if (a > max_val)
            max_val = a;
   }
   
   if (max_val < 1e-8f) {
        memset(y, 0, rows * sizeof(float));
        return;
   }
   float int8_scale = 127.0f / max_val;
   for (int i = 0; i < cols; i++){
       int q = roundf(x[i]*int8_scale);
       q = q > 127 ? 127 : q < -127 ? -127 : q;
       qx[i] = (int8_t)q;
   }

   job.t = t;
   job.qx = qx;
   job.y = y;
   job.int8_scale = int8_scale;
   job.row_end = rows;
   job.row_mid = (rows + 1) / 2;
   
   Profile main_profile = {0};
   job.worker_profile = (Profile){0};

   int32_t matvec_start = esp_timer_get_time();
   job.caller = xTaskGetCurrentTaskHandle();

   xTaskNotifyGive(worker_handle);

   // Execute task for CPU 0
   matvec_qt_rows(job.t, job.qx, job.y, 0, job.row_mid, job.int8_scale, &main_profile);

   // Wait for worker task to finish
   ulTaskNotifyTake(pdTRUE, portMAX_DELAY);

   profile->total_matvec_us += esp_timer_get_time() - start;

   profile->total_dot_us += esp_timer_get_time() - matvec_start;

}

extern void float16_to_float32(const uint16_t *src, float *dst);

static void embedding_lookup(const Tensor *t, int token, float *y){
   int cols = t -> cols;
   const uint8_t *row = t -> data + token*((cols + 1)/2);
  
   for (int c = 0; c < cols; c++){
       uint8_t packed = *(row + c/2); // can also do row[c/2]
       int q = ((packed >> (c%2)*4) & 0xF) - 8;
      
       float scale;
       float16_to_float32(t->scales + token*t->n_groups + c/t->group, &scale);

       y[c] = q*scale;
   }

}

static void rmsnorm(const FPTensor *t, const float *x, int d, float *y){
   float sum = 0.0f;

   for (int i = 0; i < d; i++){
       sum += x[i]*x[i];
   }

   float inv_rms = 1.0f / sqrtf(sum / d + 1e-5f);
  
   for (int i = 0; i < d; i++){
       float data;
       float16_to_float32(t->data + i, &data);
       y[i] = x[i]*data*inv_rms;
   }
}

static void rope(float *x, int pos, int n_heads, int hd, float theta) {
    static float freq[128], cs[128], sn[128];
    static int cached_pos = -1, cached_hd = 0;
    static float cached_theta = 0;

    int half = hd / 2;
    if (half > 128) abort();

    // Compute frequencies once
    if (cached_hd != hd || cached_theta != theta) {
        for (int j = 0; j < half; j++)
            freq[j] = powf(theta, -(2.0f * j) / hd);

        cached_hd = hd;
        cached_theta = theta;
        cached_pos = -1;
    }

    // Compute sin/cos once per position
    if (cached_pos != pos) {
        for (int j = 0; j < half; j++) {
            float angle = pos * freq[j];
            cs[j] = cosf(angle);
            sn[j] = sinf(angle);
        }
        cached_pos = pos;
    }

    // Apply rotation to every head
    for (int h = 0; h < n_heads; h++) {
        float *head = x + h * hd;

        for (int j = 0; j < half; j++) {
            float a = head[j];
            float b = head[j + half];

            head[j]        = a * cs[j] - b * sn[j];
            head[j + half] = a * sn[j] + b * cs[j];
        }
    }
}

extern void dot_qk(const float *q, const float *kcache, int kvdim, int n_tokens, float scale, int head_dim, float *scores);

static void attention(
    const float *q, const float *k, const float *v,
    float *out, float *scores, float *kcache, float *vcache,
    int pos, const Config *c, Profile *profile) {

    int nh = c->num_attn_heads;
    int nkvh = c->num_key_value_heads;
    int hd = c->head_dim;
    int kvdim = nkvh * hd;

    // KV cache update
    memcpy(kcache + pos * kvdim, k, kvdim * sizeof(float));
    memcpy(vcache + pos * kvdim, v, kvdim * sizeof(float));

    const float scale = 1.0f / sqrtf((float)hd);

    for (int n = 0; n < nh; n++) {
        int nkv = n / (nh / nkvh);

        const float *qp = q + n*hd;
        const float *kp = kcache + nkv*hd; 

        dot_qk(q + n*hd, kcache + nkv*hd, kvdim, pos+1, scale, hd, scores);
        // Softmax maximum
        float maxval = scores[0];
        for (int i = 0; i <= pos; i++) {
            if (scores[i] > maxval) maxval = scores[i];
        }

        // Softmax exponentials + sum
        float sum = 0.0f;
        for (int i = 0; i <= pos; i++) {
            scores[i] = expf(scores[i] - maxval);
            sum += scores[i];
        }

        // Softmax normalization
        for (int i = 0; i <= pos; i++) {
            scores[i] /= sum;
        }

        // Weighted V accumulation
        // Initialize output
        float *out_head = out + n*hd;
        for (int h = 0; h < hd; h++)
            out_head[h] = 0.0f;
        for (int token = 0; token <= pos; token++) {
            float *v = vcache + token * kvdim + nkv * hd;
            float score = scores[token];
            for (int h = 0; h < hd; h++) {
                out_head[h] += score * v[h];
            }
        }
    }

}

typedef struct {
    double abs_sum;
    double rel_sum;
    float max_abs;
    size_t count;
} ErrorStats;

static void add_errors(
    ErrorStats *stats,
    const float *reference,
    const float *result,
    int n
) {
    for (int i = 0; i < n; i++) {
        float error = fabsf(reference[i] - result[i]);

        stats->abs_sum += error;
        stats->rel_sum += error /
            fmaxf(fabsf(reference[i]), 1e-3f);

        if (error > stats->max_abs)
            stats->max_abs = error;

        stats->count++;
    }
}

static void print_errors(const char *name, ErrorStats *s) {
    if (s->count == 0) return;

    printf("MAE(9e)=%.9e, max_abs(9e)=%.9e\n",
       s->abs_sum / s->count, s->max_abs);
    printf(
        "%s: MAE=%.6f, mean_rel=%.3f%%, max_abs=%.6f\n",
        name,
        s->abs_sum / s->count,
        100.0 * s->rel_sum / s->count,
        s->max_abs
    );
}

static struct {
    int8_t *qx;
} int8_bench;


static void ffn(DecoderLayer *l, float *x, float *out,
                float *gp, float *up, Profile *profile) {
    matvec_qt_int8(&l->gate_proj, x, gp, int8_bench.qx, profile);
    matvec_qt_int8(&l->up_proj, x, up, int8_bench.qx, profile);
    // SwiGLU
    for (int i = 0; i < l->gate_proj.rows; i++) {
        float silu = gp[i] / (1.0f + expf(-gp[i]));
        gp[i] = silu * up[i];
    }
    // Project back to hidden dimension
    matvec_qt_int8(&l->down_proj, gp, out, int8_bench.qx, profile);
}

static void scratch_free(Scratch *s){
   free(s->x);
   free(s->q);
   free(s->k);
   free(s->v);
   free(s->scores);
   free(s->gate_proj);
   free(s->up_proj);
   free(s->tmp);
   free(s->vocab_out);
   free(s->kcache);
   free(s->vcache);

   memset(s, 0, sizeof(*s));
}

static int init_scratch(Scratch *s, const Config *c, int max_tokens){
   memset(s, 0, sizeof(*s));

   int V = c->vocab_size;
   int embedding_dim = c->hidden_size;
   int n_layers = c->num_hidden_layers;
   int ffn_dim = c->intermediate_size;
   int kv_head_dim = c->num_key_value_heads*c->head_dim;

   s->x = malloc(embedding_dim*sizeof(float));
   s->q = heap_caps_aligned_alloc(16, embedding_dim*sizeof(float), MALLOC_CAP_8BIT);
   s->k = malloc(kv_head_dim*sizeof(float));
   s->v = malloc(kv_head_dim*sizeof(float));

   s->scores = malloc(max_tokens*sizeof(float));
   s->gate_proj = malloc(ffn_dim*sizeof(float));
   s->up_proj = malloc(ffn_dim*sizeof(float));
  
   s->tmp = malloc(embedding_dim*sizeof(float));
   s->vocab_out = malloc(V*sizeof(float));
  
   size_t cache_size = (size_t) n_layers*max_tokens*kv_head_dim;
   #ifdef ESP_PLATFORM
        s->kcache = heap_caps_aligned_calloc(16, cache_size, sizeof(float), MALLOC_CAP_SPIRAM);
        s->vcache = heap_caps_aligned_calloc(16, cache_size, sizeof(float), MALLOC_CAP_SPIRAM);
   #else
        s->kcache = calloc(cache_size, sizeof(float));
        s->vcache = calloc(cache_size, sizeof(float));
   #endif

   s->max_tokens = max_tokens;

   if (!s->x || !s->q || !s->k || !s->v ||
       !s->scores || !s->gate_proj || !s->up_proj ||
       !s->tmp || !s->vocab_out ||
       !s->kcache || !s->vcache) {
       scratch_free(s);
       return -1;
   }
   return 0;
}

static int llm_forward(Model *m, int token, int pos, Scratch *s, int max_tokens, Profile *profile) {

   Config *c = &m->cfg; // arg expcts address (or pointer), m->Tensor just returns struct, we also need its address, hence &m->Tensor.

   if (pos < 0 || pos >= max_tokens ||
       token < 0 || token >= c->vocab_size)
       return -1;

   int kv_dim = c->num_key_value_heads*c->head_dim;

   embedding_lookup(&m->embed_tokens, token, s->x);

   for (int l = 0; l < c->num_hidden_layers; l++){
       rmsnorm(&m->layers[l].input_layernorm, s->x, c->hidden_size, s->tmp);

       matvec_qt_int8(&m->layers[l].q_proj, s->tmp, s->q, int8_bench.qx, profile);

       matvec_qt_int8(&m->layers[l].k_proj, s->tmp, s->k, int8_bench.qx, profile);

       matvec_qt_int8(&m->layers[l].v_proj, s->tmp, s->v, int8_bench.qx, profile);

       rope(s->q, pos, c->num_attn_heads, c->head_dim, c->rope_theta);
       rope(s->k, pos, c->num_key_value_heads, c->head_dim, c->rope_theta);

       size_t offset = l*max_tokens*kv_dim;

       float *kc = s->kcache + offset;
       float *vc = s->vcache + offset; // can't do s->kcache+= ;(modifies base pointer)

       attention(s->q, s->k, s->v, s->tmp, s->scores, kc, vc, pos, c, profile);

       matvec_qt_int8(&m->layers[l].o_proj, s->tmp, s->q, int8_bench.qx, profile);

       for (int d = 0; d < c->hidden_size; d++){
           s->x[d] += s->q[d];  
       }

       rmsnorm(&m->layers[l].post_attn_ln, s->x, c->hidden_size, s->tmp);

       ffn(&m->layers[l], s->tmp, s->q, s->gate_proj, s->up_proj, profile);

       for (int d = 0; d < c->hidden_size; d++){
           s->x[d] += s->q[d];  
       }
   }

   rmsnorm(&m->ln, s->x, c->hidden_size, s->tmp);

   matvec_qt_int8(&m->lm_head, s->tmp, s->vocab_out, int8_bench.qx, profile);

   return 0;
}
#endif // LLM_H
