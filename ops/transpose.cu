#include <cstdio>
#include <cstdlib>

__global__ void transpose(float* in, float* out, int num_rows, int num_cols) {
    int col = blockIdx.x * blockDim.x + threadIdx.x;
    int row = blockIdx.y * blockDim.y + threadIdx.y;

    if (row < num_rows && col < num_cols) {
      out[col * num_rows + row] = in[row * num_cols + col];
    }
}

int main() {
    int rows = 2;
    int cols = 3;

    int bytes = rows*cols*sizeof(float); // 6 * 4 bytes = 24 bytes

    float *h_a = (float*)malloc(bytes);
    float *h_b = (float*)malloc(bytes);

    float *d_a, *d_b;
    
    cudaMalloc((void**)&d_a, bytes);
    cudaMalloc((void**)&d_b, bytes);

    cudaMemcpy(d_a, h_a, bytes, cudaMemcpyHostToDevice);

    dim3 threadsPerBlock(16, 16);

    dim3 blocksPerGrid(
        (cols + threadsPerBlock.x - 1) / threadsPerBlock.x,
        (rows + threadsPerBlock.y - 1) / threadsPerBlock.y
    );

    transpose<<<blocksPerGrid, threadsPerBlock>>>(d_a, d_b, rows, cols);

    printf("%s\n", cudaGetErrorString(cudaGetLastError()));

    cudaMemcpy(h_b, d_b, bytes, cudaMemcpyDeviceToHost);

    printMatrix(h_b, cols, rows);

    cudaFree(d_a);
    cudaFree(d_b);
    free(h_a);
    free(h_b);

    return 0;
}

