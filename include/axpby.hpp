#pragma once
#include <hip/hip_runtime.h>
#include <iostream>
#include <cstdlib>

#define HIP_CHECK(cmd)                                                         \
    do {                                                                       \
        hipError_t err = (cmd);                                                \
        if (err != hipSuccess) {                                               \
            std::cerr << "HIP Error: " << hipGetErrorString(err)               \
                      << " at " << __FILE__ << ":" << __LINE__ << std::endl;   \
            std::exit(EXIT_FAILURE);                                           \
        }                                                                      \
    } while (0)

// Host wrapper for C = alpha * A + beta * B on device pointers
void launch_axpby(float alpha, const float* d_A,
                  float beta,  const float* d_B,
                  float* d_C,  int N);

// Host wrapper to fill a device vector with a constant scalar
void launch_fill(float* d_vec, float value, int N);id launch_fill(float* d_vec, float value, int N);