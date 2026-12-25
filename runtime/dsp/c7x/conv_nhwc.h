/* SPDX-License-Identifier: MIT */
#ifndef C7X_CONV_NHWC_H_
#define C7X_CONV_NHWC_H_

#include "c7x_cmd_proto.h"

int c7x_conv_nhwc(const struct c7x_conv_nhwc_desc *d);
int c7x_pool3x3s2_nhwc(const struct c7x_conv_nhwc_desc *d);

#endif
