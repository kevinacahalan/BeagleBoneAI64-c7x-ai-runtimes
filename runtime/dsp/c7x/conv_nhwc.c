/* SPDX-License-Identifier: MIT */
/*
 * uint8 NHWC convolution on the C71x + MMA.
 *
 * One MMA tile multiplies 64 output pixels x 64 inputs by 64 inputs x 64 output channels in 64
 * cycles. Neighbouring output pixels need the same kernel spot a fixed distance apart, so SE0 can
 * walk [kernel row][kernel spot][64 channels][output row][output pixel] over the picture itself:
 * nothing is copied. SE1 streams the weights once around for every 64 output pixels.
 */

#ifdef __C7X_HOSTEM__
#include "c7x_host_emulation.h"
#else
#include <c7x.h>
#endif

#include <stdint.h>
#include <string.h>

#include "conv_nhwc.h"

#ifdef __C7X_HOSTEM__

/* TI's emulator keeps only 16 of the 64 MMA result rows, so on a PC this is plain C. */
static int32_t down(int32_t v, uint32_t bits)
{
	return (v + (1 << (bits - 1u))) >> bits;
}

static int32_t clamp(int32_t v, int32_t lo, int32_t hi)
{
	return v < lo ? lo : (v > hi ? hi : v);
}

int c7x_conv_nhwc(const struct c7x_conv_nhwc_desc *d)
{
	const int8_t  *w    = (const int8_t *)(uintptr_t)d->weights;
	const int16_t *mult = (const int16_t *)(uintptr_t)d->mult;
	const int32_t *bias = (const int32_t *)(uintptr_t)d->bias;
	uint32_t in_tiles = d->tiles_c * d->tiles_x * d->tiles_y;
	uint32_t y, x, c, ty, tx, tc, i;

	for (y = 0; y < d->out_h; y++) {
		for (x = 0; x < d->out_w; x++) {
			const uint8_t *src = (const uint8_t *)(uintptr_t)d->src + (y * d->src_row + x * d->src_px) * d->step;
			uint8_t *dst = (uint8_t *)(uintptr_t)d->dst + y * d->dst_row + x * d->dst_px;

			for (c = 0; c < d->out_tiles * 64u; c++) {
				const int8_t *wc = w + (uint64_t)(c >> 6) * in_tiles * 4096u + (c & 63u) * 64u;
				int32_t sum = 0, r;

				for (ty = 0; ty < d->tiles_y; ty++) {
					for (tx = 0; tx < d->tiles_x; tx++) {
						for (tc = 0; tc < d->tiles_c; tc++, wc += 4096) {
							const uint8_t *a = src + ty * d->src_row + tx * d->src_px + tc * 64u;

							for (i = 0; i < 64u; i++) {
								sum += (int32_t)a[i] * wc[i];
							}
						}
					}
				}
				r = clamp(down(sum, d->shift), -32768, 32767) * mult[c] + bias[c];
				if (d->add) {
					const uint8_t *a = (const uint8_t *)(uintptr_t)d->add + y * d->add_row + x * d->dst_px + c;

					r += ((d->flags & C7X_NHWC_ADD_SIGNED) ? (int32_t)*(const int8_t *)a : (int32_t)*a) * d->add_mult;
				}
				dst[c] = (d->flags & C7X_NHWC_DST_SIGNED) ? (uint8_t)clamp(down(r, d->q), -128, 127)
									 : (uint8_t)clamp(down(r, d->q), 0, 255);
				if (d->keep) {
					((int8_t *)(uintptr_t)d->keep)[y * d->keep_row + x * d->dst_px + c] =
						(int8_t)clamp(down(r, d->q + 1u), -128, 127);
				}
			}
		}
	}
	return 0;
}

int c7x_pool3x3s2_nhwc(const struct c7x_conv_nhwc_desc *d)
{
	uint32_t y, x, c, ky, kx;

	for (y = 0; y < d->out_h; y++) {
		for (x = 0; x < d->out_w; x++) {
			for (c = 0; c < d->out_tiles * 64u; c++) {
				const uint8_t *a = (const uint8_t *)(uintptr_t)d->src + 2u * (y * d->src_row + x * d->src_px) + c;
				uint8_t best = 0;

				for (ky = 0; ky < 3u; ky++) {
					for (kx = 0; kx < 3u; kx++) {
						uint8_t v = a[ky * d->src_row + kx * d->src_px];

						best = v > best ? v : best;
					}
				}
				((uint8_t *)(uintptr_t)d->dst)[y * d->dst_row + x * d->dst_px + c] = best;
			}
		}
	}
	return 0;
}

#else

#define TILE 64u

static inline void open_mma(uint32_t in_tiles, uint32_t shift)
{
	__HWA_CONFIG_REG cfg;
	__HWA_OFFSET_REG off;

	memset(&cfg, 0, sizeof(cfg));
	memset(&off, 0, sizeof(off));
	cfg.A_ATYPE   = __MMA_A_CONFIG_ATYPE_UINT8;
	cfg.B_BTYPE   = __MMA_B_CONFIG_SIZE8;
	cfg.B_ORDER   = __MMA_B_CONFIG_COL;
	cfg.B_BSWPER  = TILE;
	cfg.B_BRSTPER = TILE;
	cfg.C_ATYPE   = __MMA_C_CONFIG_ATYPE_UA;
	cfg.C_BTYPE   = __MMA_C_CONFIG_BTYPE_INT8;
	cfg.C_OPSTART = __MMA_C_CONFIG_OPSTART_OPERATION0;
	/* The first tile starts a new sum, the others add to it. */
	cfg.C_OPERATION0 = __MMA_C_CONFIG_MUL;
	cfg.C_OPERATION1 = in_tiles == 1u ? __MMA_C_CONFIG_MUL : __MMA_C_CONFIG_MULPLUS;
	cfg.C_OP0PER   = TILE;
	cfg.C_OP1PER   = in_tiles == 1u ? TILE : (in_tiles - 1u) * TILE;
	cfg.C_BSWPER   = TILE;
	cfg.C_HWLDDST  = __MMA_C_CONFIG_HWLDDST_X1;
	cfg.C_HWLDTYPE = __MMA_C_CONFIG_HWLDTYPE_INT32;
	cfg.C_CRRSTPER = TILE;
	cfg.C_CWRSTPER = TILE;
	cfg.C_CRSWPER  = in_tiles * TILE;
	cfg.C_CWSWPER  = in_tiles * TILE;
	/* 16-bit results: two transfers for a row of 64. */
	cfg.X_CTYPE    = __MMA_X_CONFIG_CTYPE_INT32;
	cfg.X_XTYPE    = __MMA_X_CONFIG_XTYPE_INT16;
	cfg.X_SHIFT    = shift;
	cfg.X_RE       = 1u;
	cfg.X_SAT      = 1u;
	cfg.X_CRRSTPER = 2u * TILE;
	cfg.X_CSWPER   = 2u * TILE;
	cfg.PARITYCTRL = __MMA_NORMAL;
	__HWAOPEN(cfg, off, __MMA_OPEN_FSM_RESET);
}

/* Everything one row of 64 results needs to become 64 output bytes. */
struct finish {
	short32 m_lo, m_hi;
	int16   b0, b1, b2, b3;
	short16 am;
	uint16  q, q1;
	uchar64 order; /* two packs leave channel c + 16 * n at 4 * c + (3, 1, 2, 0)[n]; this undoes it */
};

/*
 * Turn `count` rows of results into pixels. kind: bit 0 add, bit 1 keep. The branches on `kind`
 * and the signs are constant per call and hoisted out by inlining with literal arguments.
 */
static inline __attribute__((always_inline))
void finish_pixels(const struct finish *f, uint8_t *restrict dst, const uint8_t *restrict add,
		   int8_t *restrict keep, uint32_t px, uint32_t count,
		   int has_add, int add_signed, int is_signed, int has_keep)
{
	short32 m_lo = f->m_lo, m_hi = f->m_hi;
	int16 b0 = f->b0, b1 = f->b1, b2 = f->b2, b3 = f->b3;
	short16 am = f->am;
	uint16 q = f->q, q1 = f->q1;
	uchar64 order = f->order;
	uint32_t i;

	#pragma MUST_ITERATE(1, 64, )
	for (i = 0; i < count; i++) {
		short32 lo, hi;
		int16 r0, r1, r2, r3;

		__HWAXFER(0);
		__HWAADV();
		lo = __as_short32(__HWARCV(0));
		__HWAADV();
		__HWAXFER(0);
		__HWAADV();
		hi = __as_short32(__HWARCV(0));
		__HWAADV();
		r0 = __mpy_ext(lo.lo, m_lo.lo) + b0;
		r1 = __mpy_ext(lo.hi, m_lo.hi) + b1;
		r2 = __mpy_ext(hi.lo, m_hi.lo) + b2;
		r3 = __mpy_ext(hi.hi, m_hi.hi) + b3;
		if (has_add) {
			const uint8_t *a = add + (uint64_t)i * px;
			short32 al, ah;

			if (add_signed) {
				al = __vload_unpack_short((__char32_ptr)a);
				ah = __vload_unpack_short((__char32_ptr)(a + 32));
			} else {
				al = __as_short32(__vload_unpack_short((__uchar32_ptr)a));
				ah = __as_short32(__vload_unpack_short((__uchar32_ptr)(a + 32)));
			}
			r0 += __mpy_ext(al.lo, am);
			r1 += __mpy_ext(al.hi, am);
			r2 += __mpy_ext(ah.lo, am);
			r3 += __mpy_ext(ah.hi, am);
		}
		{
			short32 s0 = __pack_sat(__shift_right_round(r0, q), __shift_right_round(r1, q));
			short32 s1 = __pack_sat(__shift_right_round(r2, q), __shift_right_round(r3, q));

			if (is_signed) {
				*(__uchar64_ptr)(dst + (uint64_t)i * px) = __permute(order, __as_uchar64(__pack_sat(s0, s1)));
			} else {
				*(__uchar64_ptr)(dst + (uint64_t)i * px) = __permute(order, __pack_usat(s0, s1));
			}
		}
		if (has_keep) {
			short32 s0 = __pack_sat(__shift_right_round(r0, q1), __shift_right_round(r1, q1));
			short32 s1 = __pack_sat(__shift_right_round(r2, q1), __shift_right_round(r3, q1));

			*(__uchar64_ptr)(keep + (uint64_t)i * px) = __permute(order, __as_uchar64(__pack_sat(s0, s1)));
		}
	}
}

/* Results for pixels past the picture's edge: read them so the counters stay in step. */
static inline void skip_pixels(uint32_t count)
{
	__uchar64 sink = (__uchar64)(0);
	uint32_t i;

	for (i = 0; i < count; i++) {
		__HWAXFER(0);
		__HWAADV();
		sink ^= __HWARCV(0);
		__HWAADV();
		__HWAXFER(0);
		__HWAADV();
		sink ^= __HWARCV(0);
		__HWAADV();
	}
	if (__horizontal_add(__as_long8(sink)) == 0x123456789abcdefll) {
		__asm(" NOP");
	}
}

int c7x_conv_nhwc(const struct c7x_conv_nhwc_desc *d)
{
	const int16_t *mult = (const int16_t *)(uintptr_t)d->mult;
	const int32_t *bias = (const int32_t *)(uintptr_t)d->bias;
	uint32_t in_tiles = d->tiles_c * d->tiles_x * d->tiles_y;
	/* 64 output pixels at a time: 1 row of 64, 2 of 32 or 4 of 16. */
	uint32_t cols = d->out_w <= 16u ? 16u : (d->out_w <= 32u ? 32u : 64u);
	uint32_t rows = TILE / cols;
	uint32_t blocks = ((d->out_h + rows - 1u) / rows) * ((d->out_w + cols - 1u) / cols);
	uint32_t y0, x0, nt, i;
	struct finish f;

	if (in_tiles == 0u || d->out_tiles == 0u || ((d->dst | d->add | d->keep | d->weights) & 63ull) != 0ull) {
		return -1;
	}
	f.am = (__short16)((int16_t)d->add_mult);
	f.q  = (__uint16)(d->q);
	f.q1 = (__uint16)(d->q + 1u);

	{
		static const uint8_t place[4] = {3u, 1u, 2u, 0u};
		uint8_t order[64] __attribute__((aligned(64)));

		for (i = 0; i < 64u; i++) {
			order[i] = (uint8_t)(4u * (i & 15u) + place[i >> 4]);
		}
		f.order = *(__uchar64_ptr)order;
	}

	open_mma(in_tiles, d->shift);
	__HWAADV();
	{
		__SE_FLAGS flags = __SE_FLAGS_default();
		__STRM_TEMPLATE p = (__uint16)(0);

		flags.DIMFMT  = __SE_DIMFMT_2D;
		flags.ELETYPE = __SE_ELETYPE_8BIT;
		flags.VECLEN  = __SE_VECLEN_64ELEMS;
		p = __set_ICNT0(p, d->out_tiles * in_tiles * 4096u);
		p = __set_ICNT1_DIM1(p, blocks + 1u, 0);
		p = __set_SE_FLAGS(p, &flags, NULL);
		__SE1_OPEN((const void *)(uintptr_t)d->weights, p);
	}
	for (i = 0; i < TILE; i++) {
		__HWALDB(__SE1ADV(uchar64));
		__HWAADV();
	}

	for (y0 = 0; y0 < d->out_h; y0 += rows) {
		uint32_t n_rows = d->out_h - y0 < rows ? d->out_h - y0 : rows;

		for (x0 = 0; x0 < d->out_w; x0 += cols) {
			uint32_t n_cols = d->out_w - x0 < cols ? d->out_w - x0 : cols;
			const uint8_t *src = (const uint8_t *)(uintptr_t)d->src +
				((uint64_t)y0 * d->src_row + (uint64_t)x0 * d->src_px) * d->step;

			for (nt = 0; nt < d->out_tiles; nt++) {
				uint64_t at = (uint64_t)x0 * d->dst_px + nt * 64u;
				uint32_t r;

				{
					__SE_FLAGS flags = __SE_FLAGS_default();
					__STRM_TEMPLATE p = (__uint16)(0);

					flags.DIMFMT  = __SE_DIMFMT_6D;
					flags.ELETYPE = __SE_ELETYPE_8BIT;
					flags.VECLEN  = __SE_VECLEN_64ELEMS;
					p = __set_ICNT0(p, 64u);
					p = __set_ICNT1_DIM1(p, cols, (int32_t)(d->src_px * d->step));
					p = __set_ICNT2_DIM2(p, rows, (int32_t)(d->src_row * d->step));
					p = __set_ICNT3_DIM3(p, d->tiles_c, 64);
					p = __set_ICNT4_DIM4(p, d->tiles_x, (int32_t)d->src_px);
					p = __set_ICNT5_DIM5(p, d->tiles_y, (int32_t)d->src_row);
					p = __set_SE_FLAGS(p, &flags, NULL);
					__SE0_OPEN(src, p);
				}
				/* Multiply one tile while the next one's weights load. */
				for (i = 0; i < in_tiles * TILE; i++) {
					__HWALDAB(__SE0ADV(uchar64), __SE1ADV(uchar64));
					__HWAOP(0);
					__HWAADV();
				}
				__SE0_CLOSE();

				f.m_lo = *(__short32_ptr)(mult + nt * 64u);
				f.m_hi = *(__short32_ptr)(mult + nt * 64u + 32u);
				f.b0 = *(__int16_ptr)(bias + nt * 64u);
				f.b1 = *(__int16_ptr)(bias + nt * 64u + 16u);
				f.b2 = *(__int16_ptr)(bias + nt * 64u + 32u);
				f.b3 = *(__int16_ptr)(bias + nt * 64u + 48u);

				__HWAFENCE_OPXFER();
				for (r = 0; r < n_rows; r++) {
					uint8_t *dst = (uint8_t *)(uintptr_t)d->dst + (uint64_t)(y0 + r) * d->dst_row + at;
					const uint8_t *add = (const uint8_t *)(uintptr_t)d->add + (uint64_t)(y0 + r) * d->add_row + at;
					int8_t *keep = (int8_t *)(uintptr_t)d->keep + (uint64_t)(y0 + r) * d->keep_row + at;

					if (d->flags & C7X_NHWC_DST_SIGNED) {
						finish_pixels(&f, dst, add, keep, d->dst_px, n_cols, 0, 0, 1, 0);
					} else if (!d->add) {
						finish_pixels(&f, dst, add, keep, d->dst_px, n_cols, 0, 0, 0, 0);
					} else if (d->keep) {
						finish_pixels(&f, dst, add, keep, d->dst_px, n_cols, 1, 0, 0, 1);
					} else if (d->flags & C7X_NHWC_ADD_SIGNED) {
						finish_pixels(&f, dst, add, keep, d->dst_px, n_cols, 1, 1, 0, 0);
					} else {
						finish_pixels(&f, dst, add, keep, d->dst_px, n_cols, 1, 0, 0, 0);
					}
					skip_pixels(cols - n_cols);
				}
				skip_pixels((rows - n_rows) * cols);
			}
		}
	}
	__SE1_CLOSE();
	__HWACLOSE(0);
	return 0;
}

int c7x_pool3x3s2_nhwc(const struct c7x_conv_nhwc_desc *d)
{
	uint32_t y, x, t;

	for (y = 0; y < d->out_h; y++) {
		for (t = 0; t < d->out_tiles; t++) {
			uint8_t *restrict dst = (uint8_t *)(uintptr_t)d->dst + (uint64_t)y * d->dst_row + t * 64u;
			__SE_FLAGS flags = __SE_FLAGS_default();
			__STRM_TEMPLATE p = (__uint16)(0);

			flags.DIMFMT  = __SE_DIMFMT_4D;
			flags.ELETYPE = __SE_ELETYPE_8BIT;
			flags.VECLEN  = __SE_VECLEN_64ELEMS;
			p = __set_ICNT0(p, 64u);
			p = __set_ICNT1_DIM1(p, 3u, (int32_t)d->src_px);
			p = __set_ICNT2_DIM2(p, 3u, (int32_t)d->src_row);
			p = __set_ICNT3_DIM3(p, d->out_w, (int32_t)(2u * d->src_px));
			p = __set_SE_FLAGS(p, &flags, NULL);
			__SE0_OPEN((const uint8_t *)(uintptr_t)d->src + (uint64_t)y * 2u * d->src_row + t * 64u, p);
			for (x = 0; x < d->out_w; x++) {
				uchar64 v0 = __SE0ADV(uchar64);
				uchar64 v1 = __SE0ADV(uchar64);
				uchar64 v2 = __SE0ADV(uchar64);
				uchar64 v3 = __SE0ADV(uchar64);
				uchar64 v4 = __SE0ADV(uchar64);
				uchar64 v5 = __SE0ADV(uchar64);
				uchar64 v6 = __SE0ADV(uchar64);
				uchar64 v7 = __SE0ADV(uchar64);
				uchar64 v8 = __SE0ADV(uchar64);

				v0 = __max(__max(__max(v0, v1), __max(v2, v3)), __max(__max(v4, v5), __max(v6, v7)));
				*(__uchar64_ptr)(dst + (uint64_t)x * d->dst_px) = __max(v0, v8);
			}
			__SE0_CLOSE();
		}
	}
	return 0;
}
#endif
