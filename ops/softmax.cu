#include <cmath>

void softmax_cpu(float* in, float* out, int n, int d){
    // For each row,
    // 1. Find max value m
    // 2. Compute e^(x_i,j - m) and sum
    // 3. Normalize each value by sum
    for (int row = 0; row < n; row++) {

        float max = in[row * d];
        for (int col = 1; col < d; col++) {
            if (in[row * d + col] > max) {
                max = in[row * d + col];
            }
        }

        float sum = 0.0f;
        for (int col = 0; col < d; col++) {
            sum += expf(in[row * d + col] - max);
        }

        for (int col = 0; col < d; col++) {
            out[row * d + col] = expf(in[row * d + col] - max) / sum;
        }
    }
}

__global__ void softmax_kernel(float* in, float* out, int n, int d) {
    int row = blockIdx.y * blockDim.y + threadIdx.y;
    int col = blockIdx.x * blockDim.x + threadIdx.x;

    if (row < n && col < d) {
        // Every thread computes the max and sum of the row
        // Redundant, will improve later
        float max = in[row * d];
        for (int i = 1; i < d; i++) {
            if (in[row * d + i] > max) {
                max = in[row * d + i];
            }
        }

        float sum = 0.0f;
        for (int i = 0; i < d; i++) {
            sum += expf(in[row * d + i] - max);
        }

        out[row * d + col] = expf(in[row * d + col] - max) / sum;
    }
}