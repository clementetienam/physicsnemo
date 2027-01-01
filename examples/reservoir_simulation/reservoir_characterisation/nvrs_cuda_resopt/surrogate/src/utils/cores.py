# SPDX-FileCopyrightText: Copyright (c) 2024 - 2027 NVIDIA CORPORATION & AFFILIATES.
# SPDX-FileCopyrightText: All rights reserved.
# SPDX-License-Identifier: Apache-2.0
#
# Author: Clement Etienam
"""How many CPU cores the parallel parts use: 80 percent of those this job may use, the rest stay free."""
import os


def cores_total():
    """The cores this job may use: all of the machine's, or the share a queue or a container gave it."""
    return len(os.sched_getaffinity(0)) if hasattr(os, "sched_getaffinity") else (os.cpu_count() or 1)


def cores_to_use(spare=0.2):
    """cores_total() less the spare share, at least 1. NORNE_CPU_JOBS sets another number."""
    asked = os.environ.get("NORNE_CPU_JOBS", "").strip()
    total = cores_total()
    return max(1, min(total, int(asked)) if asked else int(total * (1.0 - spare) + 1e-9))
