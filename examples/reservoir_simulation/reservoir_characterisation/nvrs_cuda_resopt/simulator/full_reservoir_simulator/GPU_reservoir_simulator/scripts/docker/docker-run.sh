#!/bin/bash
# SPDX-FileCopyrightText: Copyright (c) 2024 - 2026 NVIDIA CORPORATION & AFFILIATES.
# SPDX-FileCopyrightText: All rights reserved.
# SPDX-License-Identifier: Apache-2.0
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
#
# Author: Clement Etienam

# General info about new container / image
CONTAINER_NAME=modulus/ressim
CONTAINER_SHORTCUT_NAME=ressim
SUBDIR_NAME=project
PORT_HOST=8890
TAG=latest

# Start container. Note that sudo is not necessary, but 
# the user won't have root rights anyway
# --rm \

#xhost +local:root

docker run \
    -it \
    --rm \
    --runtime=nvidia \
    --privileged \
    --gpus all \
    --env="DISPLAY" \
    --env="QT_X11_NO_MITSHM=1" \
    --volume="$HOME/.Xauthority:/home/developer/.Xauthority:rw" \
    --volume="/tmp/.X11-unix:/tmp/.X11-unix:rw" \
    -v /dev:/dev \
    -p ${PORT_HOST}:8888 \
    -v ${PWD}:/workspace/${SUBDIR_NAME} \
    --name ${CONTAINER_SHORTCUT_NAME} \
    ${CONTAINER_NAME}:${TAG}
