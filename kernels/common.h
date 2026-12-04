// Shared by every kernel file: fixed-width names and the few hardware instructions that are written verbatim.
// Compiled with `nvcc -ptx`: nothing here may call into the CUDA runtime library (only inline PTX and plain C++).
#pragma once

typedef unsigned char u8;
typedef signed char i8;
typedef unsigned short u16;
typedef unsigned int u32;
typedef unsigned long long u64;
typedef float f32;

#define INL static __forceinline__ __device__

// 16 bytes moved as one instruction (ld/st .v4.u32); 8 FP16 values.
struct __align__(16) V16 {
    u32 a, b, c, d;
};

// ---- FP16 <-> FP32 (FP16 values travel as raw bits: u16, or two packed in a u32, low half first) ----
INL f32 h2f(u16 h) {
    f32 f;
    asm("cvt.f32.f16 %0, %1;" : "=f"(f) : "h"(h));
    return f;
}
INL u16 f2h(f32 f) {
    u16 h;
    asm("cvt.rn.f16.f32 %0, %1;" : "=h"(h) : "f"(f));
    return h;
}
INL f32 lo(u32 w) { return h2f((u16)(w & 0xffffu)); }
INL f32 hi(u32 w) { return h2f((u16)(w >> 16)); }
INL u32 pack(f32 x, f32 y) {
    u32 w;
    asm("{ .reg .f16 l, h; cvt.rn.f16.f32 l, %1; cvt.rn.f16.f32 h, %2; mov.b32 %0, {l, h}; }" : "=r"(w) : "f"(x), "f"(y));
    return w;
}

// ---- single-instruction math (MUFU unit): 2^x and 1/x, about 1 ulp ----
INL f32 ex2(f32 x) {
    f32 y;
    asm("ex2.approx.ftz.f32 %0, %1;" : "=f"(y) : "f"(x));
    return y;
}
INL f32 rcp(f32 x) {
    f32 y;
    asm("rcp.approx.ftz.f32 %0, %1;" : "=f"(y) : "f"(x));
    return y;
}
INL f32 rsq(f32 x) {
    f32 y;
    asm("rsqrt.approx.ftz.f32 %0, %1;" : "=f"(y) : "f"(x));
    return y;
}
INL f32 fmax_(f32 a, f32 b) {
    f32 y;
    asm("max.f32 %0, %1, %2;" : "=f"(y) : "f"(a), "f"(b));
    return y;
}
INL f32 fma_(f32 a, f32 b, f32 c) {
    f32 y;
    asm("fma.rn.f32 %0, %1, %2, %3;" : "=f"(y) : "f"(a), "f"(b), "f"(c));
    return y;
}

#define LOG2E 1.4426950408889634f
#define NEG_BIG (-1e30f)  // "minus infinity" that stays finite under subtraction

// ---- warp shuffles (all 32 lanes active wherever these are used) ----
INL f32 shfl_xor(f32 v, u32 mask) {
    f32 y;
    asm volatile("shfl.sync.bfly.b32 %0, %1, %2, 0x1f, 0xffffffff;" : "=f"(y) : "f"(v), "r"(mask));
    return y;
}
INL f32 warp_sum(f32 v) {
    v += shfl_xor(v, 16);
    v += shfl_xor(v, 8);
    v += shfl_xor(v, 4);
    v += shfl_xor(v, 2);
    v += shfl_xor(v, 1);
    return v;
}
