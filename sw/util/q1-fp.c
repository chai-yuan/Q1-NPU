#include "q1-fp.h"
#include "../driver/q1-driver.h"

#include <string.h>

const char* Q1_StatusString(Q1_Status status) {
    switch (status) {
    case Q1_OK:       return "success";
    case Q1_EINVAL:   return "invalid argument or alignment";
    case Q1_ENOMEM:   return "out of memory";
    case Q1_ENOTSUP:  return "unsupported capability or format";
    case Q1_EBUSY:    return "resource is still busy";
    case Q1_EIO:      return "device I/O or execution error";
    case Q1_ETIMEOUT: return "device timeout";
    default:          return "unknown status";
    }
}

float q1_fp16_to_f32(uint16_t h) {
    uint32_t sign = (uint32_t)(h & 0x8000u) << 16;
    uint32_t exp  = (h >> 10) & 0x1fu;
    uint32_t mant = h & 0x03ffu;
    uint32_t bits;
    if (exp == 0x1fu) {
        bits = sign | 0x7f800000u | (mant << 13);
    } else if (exp == 0u) {
        if (mant == 0u) {
            bits = sign;
        } else {
            int32_t e = 1;
            while ((mant & 0x0400u) == 0u) {
                mant <<= 1;
                e--;
            }
            mant &= 0x03ffu;
            bits = sign | ((uint32_t)(e + 112) << 23) | (mant << 13);
        }
    } else {
        bits = sign | ((exp + 112u) << 23) | (mant << 13);
    }
    float out;
    memcpy(&out, &bits, sizeof out);
    return out;
}

uint16_t q1_f32_to_fp16(float f) {
    uint32_t bits;
    memcpy(&bits, &f, sizeof bits);
    uint16_t sign = (uint16_t)((bits >> 16) & 0x8000u);
    int32_t exp   = (int32_t)((bits >> 23) & 0xffu) - 127 + 15;
    uint32_t mant = bits & 0x7fffffu;
    if (exp >= 31) {
        if (((bits >> 23) & 0xffu) == 0xffu && mant != 0u)
            return (uint16_t)(sign | 0x7e00u);
        return (uint16_t)(sign | 0x7c00u);
    }
    if (exp <= 0) {
        if (exp < -10)
            return sign;
        mant = (mant | 0x800000u) >> (1 - exp);
        return (uint16_t)(sign | ((mant + 0x1000u) >> 13));
    }
    return (uint16_t)(sign | ((uint16_t)exp << 10) | ((mant + 0x1000u) >> 13));
}

float q1_bf16_to_f32(uint16_t b) {
    uint32_t bits = (uint32_t)b << 16;
    float out;
    memcpy(&out, &bits, sizeof out);
    return out;
}

uint16_t q1_f32_to_bf16(float f) {
    uint32_t bits;
    memcpy(&bits, &f, sizeof bits);
    if (((bits >> 23) & 0xffu) != 0xffu) {
        uint32_t lsb = (bits >> 16) & 1u;
        bits += 0x7fffu + lsb;
    }
    return (uint16_t)(bits >> 16);
}
