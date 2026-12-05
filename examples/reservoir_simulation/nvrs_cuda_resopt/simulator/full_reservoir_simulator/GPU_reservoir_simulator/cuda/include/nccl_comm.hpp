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

// Authors: Clement Etienam, Tsubasa Onishi, Oleg Ovcharenko,
//          Nick Luiken, Issam Said
//
// nccl_comm.hpp -- stream-ordered communication for the Krylov tail.
//
// MPI is called from the host, so every halo exchange and every reduction in
// the Krylov iteration forces the host to wait for the device, call MPI, and
// launch again.  That is also what keeps a multi-rank Arnoldi step out of a
// CUDA graph: a graph can only hold work that is enqueued on a stream.  NCCL's
// all-reduce and point-to-point send/receive are enqueued on a stream and can
// be captured, so with NCCL the whole post-multigrid tail of an Arnoldi step --
// halo exchanges and reductions included -- replays as one graph on every rank.
//
// Only the Krylov tail uses it.  Assembly, the multigrid libraries and every
// host-side reduction keep MPI.  Built only when nccl.h is found
// (NVRS_HAVE_NCCL); otherwise every function below is a stub, nccl_init()
// returns false and multi-rank runs keep the MPI path.
#pragma once

#include <cstddef>

#include "common.hpp"
#include "grid.hpp"

namespace nvrs {

// Compiled with NCCL?
bool nccl_built();
// Communicator up?
bool nccl_ready();
// Create the communicator over MPI_COMM_WORLD.  Collective: every rank must
// call it at the same point, and every rank gets the same answer (false on all
// if any rank failed).  Idempotent.
bool nccl_init(const Grid& g);
void nccl_finalize();

// In place, sum over ranks, on stream st.
void nccl_allreduce_sum(Real* d, int count, cudaStream_t st);

// Point-to-point, grouped: call between nccl_group_start/end so that the sends
// and receives of one exchange are posted together and cannot deadlock.
void nccl_group_start();
void nccl_group_end();
void nccl_send(const Real* buf, size_t count, int peer, cudaStream_t st);
void nccl_recv(Real* buf, size_t count, int peer, cudaStream_t st);

}  // namespace nvrs
