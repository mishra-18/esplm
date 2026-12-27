    .section .rodata
    .balign 16

    // Address literals for Xtensa L32R
    .text
    .align  4
    .global dot_qk
    .type   dot_qk,@function

// void dot_qk(const float *q, const float *kcache, int kvdim, int n_tokens, int scale, int head_dim, float *scores);

dot_qk:
    entry a1, 32

    l32i a8, a1, 32
    srli a7, a7, 2
    movi a12, 0
    wfr f12, a6
    mov a9, a2
    slli a10, a4, 2 // kvdim * sizeof(float)

.outer:
    mov a2, a9
    mov a11, a3 // store current pointers initial value so updates are a3 += token*kvdim not (kvdim + 8*16bytes)

    wfr f0, a12
    wfr f1, a12
    wfr f2, a12
    wfr f3, a12

    loopnez a7, .inner_end
        ee.ldf.128.ip f11, f10, f9, f8, a2, 16
        ee.ldf.128.ip f7, f6, f5, f4, a3, 16
        madd.s f0, f4, f8
        madd.s f1, f5, f9
        madd.s f2, f6, f10
        madd.s f3, f7, f11
.inner_end:

    add.s f0, f0, f1
    add.s f0, f0, f2
    add.s f0, f0, f3

    mul.s f0, f0, f12

    ssi f0, a8, 0 // scores[token] = dot
    addi a8, a8, 4 // move to next score

    add a3, a11, a10

    addi a5, a5, -1
    bnez a5, .outer

    retw.n
