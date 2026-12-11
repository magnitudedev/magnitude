// GGUF block layouts. Grids and the nonlinear codebook come from magnitude-ggml.
#define QWEN_QUANTS 1
using u8 = unsigned char;
__device__ unsigned word(const u8 *p) {
    return p[0] | ((unsigned)p[1]<<8) | ((unsigned)p[2]<<16) | ((unsigned)p[3]<<24);
}
__device__ float iq_element(const u8 *w, unsigned long long i, unsigned type) {
    if (type == 20 || type == 42) {
        unsigned n = type == 20 ? 32 : 64, k = i % n;
        const u8 *b = w + (i / n) * 18;
        int code = type == 20 ? iq4_codes[(b[2+k%16] >> (4*(k/16))) & 15]
                              : (int)((b[2+k/4] >> (2*(k%4))) & 3)-1;
        return (float)*(const _Float16 *)b * code;
    }
    unsigned k = i%256, group = k/32, lane = (k/8)%4, j=k%8;
    unsigned size = type==16?66:type==17?74:type==22?82:type==18?98:type==21?110:136;
    const u8 *b = w + (i/256)*size;
    float d = (float)*(const _Float16 *)b;
    if (type == 23) {
        int scale = (b[4+group/2] >> (4*(group%2)) & 15)
                    | (((*(const unsigned short *)(b+2)) >> (2*group) & 3) << 4);
        unsigned code = b[8+16*group+k%16] >> (4*((k/16)%2)) & 15;
        return d * (scale-32) * iq4_codes[code];
    }
    unsigned signs, grid, scale;
    if (type == 16 || type == 18) {
        unsigned aux = word(b + (type==16 ? 6+8*group : 66+4*group));
        unsigned bits = (aux >> (7*lane)) & 127;
        signs = bits | ((__popc(bits)&1)<<7);
        scale = aux >> 28;
        if (type==16) {
            grid = (grid2xxs[b[2+8*group+lane]] >> (8*j)) & 255;
        } else {
            grid = (grid3xxs[b[2+k/4]] >> (8*(j%4))) & 255;
        }
        d *= (0.5f+scale)*(type==16?0.25f:0.5f);
    } else if (type==17 || type==22) {
        unsigned idx = k/8;
        if (type==17) {
            unsigned q = ((const unsigned short *)(b+2))[idx];
            unsigned bits=q>>9;
            signs=bits|((__popc(bits)&1)<<7);
            grid=(grid2xs[q&511]>>(8*j))&255;
        } else {
            unsigned code=b[2+idx]|(((b[66+group]>>(2*lane))&3)<<8);
            signs=b[34+idx];
            grid=(grid2s[code]>>(8*j))&255;
        }
        scale=(b[(type==17?66:74)+group]>>(4*(lane/2)))&15;
        d *= (0.5f+scale)*0.25f;
    } else { // IQ3_S
        unsigned code=b[2+k/4]|(((b[66+group]>>((k/4)%8))&1)<<8);
        signs=b[74+k/8];
        grid=(grid3s[code]>>(8*(j%4)))&255;
        scale=(b[106+group/2]>>(4*(group%2)))&15;
        d *= 1+2*scale;
    }
    return d*(int)grid*((signs>>j)&1?-1.f:1.f);
}
