    .text
    .align  4
    .global float16_to_float32
    .type   float16_to_float32,@function

// float16_to_float32(const uint16_t *src, float *dst);

float16_to_float32:
    entry a1, 32

    mov a6, a3
    // compute scale a6
    l16ui a2, a2, 0
    extui a3, a2, 15, 1
    slli a3, a3, 31
    extui a4, a2, 10, 5
    extui a5, a2, 0, 10

    addi a4, a4, 112
    slli a4, a4, 23
    slli a5, a5, 13

    or a3, a3, a4
    or a3, a3, a5 

    s32i.n a3, a6, 0
    retw.n
