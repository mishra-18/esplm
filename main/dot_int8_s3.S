    .section .rodata
    .balign 16

nibble_mask:
    .rept 16
    .byte 0x0F
    .endr

offset_eight:
    .rept 16
    .byte 0x08
    .endr

    // Address literals for Xtensa L32R
    .text
    .align  4
    .literal .Lmask_addr, nibble_mask
    .literal .Loffset_addr, offset_eight
    .global dot_int8_s3
    .type   dot_int8_s3,@function


// dot_int8_s3(const int8_t *a, const int8_t *b, int n, int16_t *scale, int32_t *result);

dot_int8_s3:
    entry a1, 32

    // Check min length
    blti a4, 4, .exit

    // len must be a multiple of 16 for iterations
    extui a10,a4,0,4
    bnez a10, .exit

    // Initialize accumulators
    movi.n a14, 0
    wur.accx_0 a14
    wur.accx_1 a14

    // compute num iters
    srli a10, a4, 4

    // load the constants q_mask and offset_eight
    l32r a11, .Lmask_addr
    ee.vld.128.ip q4, a11, 0

    l32r a11, .Loffset_addr
    ee.vld.128.ip q5, a11, 0

    movi a11, 4
    wsr.sar a11

    // compute scale a8
    l16ui a5, a5, 0
    extui a8, a5, 15, 1
    slli a8, a8, 31
    extui a9, a5, 10, 5
    extui a12, a5, 0, 10

    addi a9, a9, 112
    slli a9, a9, 23
    slli a12, a12, 13

    or a8, a8, a9
    or a8, a8, a12 

    // Run entire loop - 1 to use vecmulas
    addi a10, a10, -1
    ee.vld.128.ip q3, a3, 16

    loopnez a10, .loop_end
        ee.vld.l.64.ip q0, a2, 8
        ee.andq q1, q0, q4
        ee.vsr.32 q2, q0
        ee.andq q2, q2, q4
        ee.vzip.8 q1, q2
        ee.vsubs.s8 q1, q1, q5

        ee.vmulas.s8.accx.ld.ip q3, a3, 16, q1, q3

.loop_end:
    ee.vld.l.64.ip q0, a2, 8
    ee.andq q1, q0, q4
    ee.vsr.32 q2, q0
    ee.andq q2, q2, q4
    ee.vzip.8 q1, q2
    ee.vsubs.s8 q1, q1, q5

    ee.vmulas.s8.accx q1, q3

    rur.accx_0 a14
    float.s f0, a14, 0
    wfr     f1, a8
    mul.s   f0, f0, f1
    ssi     f0, a6, 0

    retw.n

.exit:
    retw.n
