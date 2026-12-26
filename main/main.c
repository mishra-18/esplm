#include <stdio.h>
#include <stdint.h>
#include <stdlib.h>
#include <string.h>      // strcmp, strtok
#include <stdbool.h>     // bool, true, false
#include "esp_heap_caps.h"
#include "freertos/FreeRTOS.h"
#include "freertos/task.h"
#include "esp_partition.h"
#include "esp_err.h"
#include "esp_timer.h"
#include "driver/usb_serial_jtag.h"
#include "driver/usb_serial_jtag_vfs.h"
#include "esp_task_wdt.h"
#include "sdkconfig.h"
#include "llm.h"

#define MODEL_BYTES 10541072
#define MAX_NEW_TOKENS 64
#define MAX_TOKENS 128
static char line[1024];
static int tokens[MAX_TOKENS];

static Model m;
static Scratch s;

static int argmax(const float *vocab_out, int n){
   int best = 0;
   for (int i = 1; i < n; i++){
       if (vocab_out[i] > vocab_out[best]){
           best = i;
       }
   }
   return best;
}

static void monitor_idle(bool enable) {
    esp_task_wdt_config_t cfg = {
        .timeout_ms = CONFIG_ESP_TASK_WDT_TIMEOUT_S * 1000,
        .idle_core_mask = enable ? 0b11 : 0b00,
        #ifdef CONFIG_ESP_TASK_WDT_PANIC
            .trigger_panic = true,
        #else
            .trigger_panic = false,
        #endif
    };
    ESP_ERROR_CHECK(esp_task_wdt_reconfigure(&cfg));
}

void app_main(void)
{
    printf("Starting ESP32 inference...\n");

    setvbuf(stdout, NULL, _IONBF, 0);
    
     // Enable blocking serial input through stdin.
    usb_serial_jtag_driver_config_t cfg = USB_SERIAL_JTAG_DRIVER_CONFIG_DEFAULT();
    
    cfg.rx_buffer_size = 2048;
    cfg.tx_buffer_size = 1024;
    

    if (!usb_serial_jtag_is_driver_installed()) {
        esp_err_t e = usb_serial_jtag_driver_install(&cfg);
        if (e != ESP_OK) {
            printf("ERR USB initialization: %s\n",
                   esp_err_to_name(e));
            return;
        }
    }
    usb_serial_jtag_vfs_use_driver();

    // Load model once at startup.
    int64_t start = esp_timer_get_time();
    const esp_partition_t *part = esp_partition_find_first(
        ESP_PARTITION_TYPE_DATA,
        (esp_partition_subtype_t)0x40,
        "model"
    );

    if (part == NULL) {
        printf("Model partition not found\n");
        return;
    }

    printf("Model partition found!\n");
    printf("Flash offset: 0x%lx\n", (unsigned long)part->address);
    printf("Partition size: %lu bytes\n", (unsigned long)part->size);

    if (MODEL_BYTES > part->size) {
        printf("Model exceeds partition size!\n");
        return;
    }

    const void *model_data;
    esp_partition_mmap_handle_t handle;

    esp_err_t err = esp_partition_mmap(
        part,
        0,
        MODEL_BYTES,
        ESP_PARTITION_MMAP_DATA,
        &model_data,
        &handle
    );

    if (err != ESP_OK) {
        printf("Mapping failed: %s\n", esp_err_to_name(err));
        return;
    }

    if(load_lm((const uint8_t *)model_data, &m, MODEL_BYTES) != 0){
       printf("Model loading failed!\n");
       esp_partition_munmap(handle);
       return;
    }

    int64_t load_us = esp_timer_get_time() - start;

    printf("Model loaded successfully\n");

    start = esp_timer_get_time();
    
    printf(" Total PSRAM free: %zu bytes\n",
    heap_caps_get_free_size(MALLOC_CAP_SPIRAM));
    
    if(init_scratch(&s, &m.cfg, MAX_TOKENS) != 0){
       printf("Scratch allocation failed!\n");
       esp_partition_munmap(handle);
       return;
    }

    printf("PSRAM free left: %zu bytes\n",
    heap_caps_get_free_size(MALLOC_CAP_SPIRAM));

    int64_t scratch_us = esp_timer_get_time() - start;

    monitor_idle(false);
    
    printf("SRAM free (pre qx allocation): %zu bytes\n",
    heap_caps_get_free_size(MALLOC_CAP_INTERNAL));
    int8_bench.qx = heap_caps_aligned_alloc(16, m.cfg.intermediate_size * sizeof(int8_t), MALLOC_CAP_INTERNAL | MALLOC_CAP_8BIT);
    
    if (!int8_bench.qx) {
        printf("INT8 allocation failed\n");
        return;
    }

    printf("SRAM free (post qx allocation): %zu bytes\n",
    heap_caps_get_free_size(MALLOC_CAP_INTERNAL));

    BaseType_t status = xTaskCreatePinnedToCore(worker_task, "worker", 4096, NULL, 1, &worker_handle, 1);
    
    if (status != pdPASS) {
        printf("Failed to create worker task\n");
        return;
    }

    monitor_idle(true);
    
    while(1) {
        printf("READY\n");
        
        if (!fgets(line, sizeof(line), stdin)) {
            clearerr(stdin);
            vTaskDelay(1);
            continue;
        }


        // Expected: RUN eso_id, token_id, ...
        const char *p = strtok(line, " \t\r\n");
        if (p == NULL || strcmp(p, "RUN") != 0){
            continue;
        }

        p = strtok(NULL, " \t\r\n");

        if (p == NULL){
            printf("ERR: Missing EOS\nEND\n");
            continue;
        }
        int eos_id = atoi(p);
        int prompt_len = 0;

        while ((p = strtok(NULL, " \t\r\n")) != NULL && prompt_len < MAX_TOKENS){
            tokens[prompt_len++] = atoi(p);
        }

        if (prompt_len == 0 || prompt_len + MAX_NEW_TOKENS > MAX_TOKENS){
            printf("ERR Invalid prompt length\nEND\n");
            continue;
        }

        start = esp_timer_get_time();
        int status = 0;
        
        monitor_idle(false);

        Profile profile = {0};
        // 1. Prefill: process every prompt token
        for (int pos = 0; pos < prompt_len; pos++) {
            if (llm_forward(&m, tokens[pos], pos, &s, MAX_TOKENS, &profile) != 0){
                fprintf(stderr, "Prefill failed at %d\n", pos);
                status = 1;
                break;
            }
        }
        int64_t total_prefill_us = esp_timer_get_time() - start;
        double _prefill_matvec_us = (double)profile.total_matvec_us;
        double _prefill_dot_us = (double)profile.total_dot_us;

        if (status) {
            monitor_idle(true);
            printf("ERR Prefill\nEND\n");
            continue;
        }
        
        int decode_forwards = 0;
        int64_t model_decode_us = 0;

        start = esp_timer_get_time();

        // 2.Autoregressive generation 
        int nh = m.cfg.num_attn_heads;
        int hd = m.cfg.head_dim;
        int num_layers = m.cfg.num_hidden_layers;
        profile = (Profile){0};

        for (int step = 0; step < MAX_NEW_TOKENS; step++){
            int next_token = argmax(s.vocab_out, m.cfg.vocab_size);

            printf("TOK %d\n", next_token);

            if (next_token == eos_id || step == MAX_NEW_TOKENS - 1)
                break;

            int pos = prompt_len + step;
            int64_t forward_start = esp_timer_get_time();
            
            if (llm_forward(&m, next_token, pos, &s, MAX_TOKENS, &profile) != 0){
                fprintf(stderr, "Decoding failed at %d\n", pos);
                status = 1;
                break;
            }

            model_decode_us += esp_timer_get_time() - forward_start;
            decode_forwards++;
        }

        double matvec_us = (double)profile.total_matvec_us;
        double dot_us = (double)profile.total_dot_us;
        
        printf(
            "STATS (Avg Per Token) [Prefill] MATVEC: %.4f ms, DOT: %.4f ms, Decode: %.4f ms\nSTATS (Avg Per Token) [Decoding] MATVEC: %.4f ms, DOT: %.4f ms, Decode: %.4f ms\n",
            _prefill_matvec_us / prompt_len / 1000.0, _prefill_dot_us / prompt_len / 1000.0, total_prefill_us / prompt_len / 1000.0,
            matvec_us / decode_forwards / 1000.0, dot_us / decode_forwards / 1000.0, model_decode_us / decode_forwards / 1000.0
        );

        int64_t total_decode_us = esp_timer_get_time() - start;
        double tok_s = model_decode_us > 0 ? decode_forwards*1000000.0 / model_decode_us: 0.0;
        
        monitor_idle(true);

        if (status){
            printf("ERR Decoding\nEND\n");
            continue;
        }
        
        printf(
            "STATS load_ms=%.3f scratch_ms=%.3f "
            "prefill_ms=%.3f decode_ms=%.3f "
            "tok/sec=%.3f",
            load_us / 1000.0,
            scratch_us / 1000.0,
            total_prefill_us / 1000.0,
            total_decode_us / 1000.0,
            tok_s
        );
        
        printf("\nEND\n");
    }
}
