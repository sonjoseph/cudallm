#include <cstdio>
#include <cstdlib>
#include "ops/ops.h"

static void printMatrix(float* matrix, int num_rows, int num_cols) {
    for (int i=0; i<num_rows; i++) {
        for (int j=0; j<num_cols; j++) {
            printf("%f ", matrix[i*num_cols + j]);
        }
        printf("\n");
    }
}

static void fillMatrix(float* matrix, int num_rows, int num_cols) {
    for (int i=0; i<num_rows*num_cols; i++) {
        matrix[i] = rand() % 10 + 1;   // Random number from 1 to 10
    }
}

int main() {
    int rows = 8;
    int cols = 6;

    int bytes = rows*cols*sizeof(float); // 6 * 4 bytes = 24 bytes

    float *h_a = (float*)malloc(bytes);
    float *h_b = (float*)malloc(bytes);

    fillMatrix(h_a, rows, cols);
    printMatrix(h_a, rows, cols);

    float *d_a, *d_b;
    
    cudaMalloc((void**)&d_a, bytes);
    cudaMalloc((void**)&d_b, bytes);

    cudaMemcpy(d_a, h_a, bytes, cudaMemcpyHostToDevice);

    dim3 threadsPerBlock(16, 16);

    dim3 blocksPerGrid(
        (cols + threadsPerBlock.x - 1) / threadsPerBlock.x,
        (rows + threadsPerBlock.y - 1) / threadsPerBlock.y
    );

    softmax_kernel<<<blocksPerGrid, threadsPerBlock>>>(d_a, d_b, rows, cols);

    printf("%s\n", cudaGetErrorString(cudaGetLastError()));

    cudaMemcpy(h_b, d_b, bytes, cudaMemcpyDeviceToHost);

    printMatrix(h_b, rows, cols);

    cudaFree(d_a);
    cudaFree(d_b);
    free(h_a);
    free(h_b);

    return 0;
}