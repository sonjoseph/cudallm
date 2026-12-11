#pragma once

void softmax_cpu(float* in, float* out, int n, int d);
__global__ void softmax_kernel(float* in, float* out, int n, int d);