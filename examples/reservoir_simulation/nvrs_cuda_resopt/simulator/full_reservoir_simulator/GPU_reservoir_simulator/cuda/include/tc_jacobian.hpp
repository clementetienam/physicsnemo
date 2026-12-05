// SPDX-FileCopyrightText: Copyright (c) 2024 - 2026 NVIDIA CORPORATION & AFFILIATES.
// SPDX-FileCopyrightText: All rights reserved.
// SPDX-License-Identifier: Apache-2.0
//
// Licensed under the Apache License, Version 2.0 (the "License");
// you may not use this file except in compliance with the License.
// You may obtain a copy of the License at
//
//     http://www.apache.org/licenses/LICENSE-2.0
//
// Unless required by applicable law or agreed to in writing, software
// distributed under the License is distributed on an "AS IS" BASIS,
// WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
// See the License for the specific language governing permissions and
// limitations under the License.
//
// Author: Clement Etienam

// tc_jacobian.hpp -- optional Tensor Core Jacobian, built with TENSORCORE=1.
//
// The default build does not compile this path and is unchanged by it.  With
// the option on, JACOBIAN TENSORCORE forms each connection block as the chain
// rule written as a matrix product,
//
//     J_conn = L_flux * L_props,
//     L_props = d(features) / d(primaries of both cells),
//     L_flux  = d(connection residual) / d(features),
//
// padded to 16x16 tiles and issued as one strided batched GEMM.  The features
// are the eleven quantities the black-oil flux is a product of (see
// src/tc_assemble.inc), so bs = 2 and bs = 3 share one tile shape.
#pragma once

#include "common.hpp"

namespace nvrs {
namespace tc {

constexpr int kTile = 16;

// Deck TCPRECISION values.
constexpr int kPrecFP32 = 0;
constexpr int kPrecTF32 = 32;

// Turn the path on for this run.  Throws if TF32 was asked for and this binary
// or this GPU cannot do it, rather than run FP32 under a TF32 label.
void enable(int precision, int validate);
bool enabled();
extern int g_precision;
extern int g_validate;

// Fill-product-scatter seconds and, under TCVALIDATE, the measured difference
// from the analytic blocks.  Prints on the calling rank.
void report();

const char* backend_name(int precision);

// Compute capability 8.0 or newer: TF32 Tensor Core instructions are available.
bool device_has_tf32();

// c[q] = a[q] * b[q] for `batch` row-major 16x16 tiles with stride 256.
void batched_operator_product(const float* a, const float* b, float* c,
                              int batch, int precision);

}  // namespace tc
}  // namespace nvrs
