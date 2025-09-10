
#include "cuda_runtime.h"
#include "device_launch_parameters.h"
#include<vector>
#include <stdio.h>
#include <chrono>
#include <iostream>

using namespace std;

void cpuMatrixMul(const vector<float>& A, const vector<float>& B, vector<float>& C, int N) {
	for (int i = 0; i < N; i++)
		for (int j = 0; j < N; j++) {
			float sum = 0;
			for (int k = 0; k < N; k++)
				sum += A[i * N + k] * B[k * N + j];
			C[i * N + j] = sum;
		}
}

//kernel function - GPU
__global__ void gpuMatrixMul(const float* A, const float* B, float* C, int N) {
	int row = blockIdx.y * blockDim.y * threadIdx.y;
	int col = blockIdx.x * blockDim.x * threadIdx.x;
	
	if (row < N && col < N) {
		float sum = 0;
		for (int k = 0; k < N; k++)
			sum += A[row * N + k] * B[k * N + col];
		C[row * N + col] = sum;
	}
}



__global__ void helloFromGPU() {
	printf("Hello from GPU thread %d!\n", threadIdx.x);
}

int main() {

	int N = 512;
	size_t size = N * N * sizeof(float);

	//alloc hosts
	vector<float> h_A(N * N, 1.0f), h_B(N * N, 2.0f), h_C_cpu(N * N, 0.0f), h_C_gpu(N * N, 0.0f);

	auto startCPU = chrono::high_resolution_clock::now();

	cpuMatrixMul(h_A, h_B, h_C_cpu, N);

	auto endCPU = chrono::high_resolution_clock::now();

	chrono::duration<float> duration = endCPU - startCPU;
	cout << "cpu time: " << duration.count() << endl;



	//alloc devices
	float* d_A, * d_B, * d_C;
	cudaMalloc(&d_A, size);
	cudaMalloc(&d_B, size);
	cudaMalloc(&d_C, size);

	cudaMemcpy(d_A, h_A.data(), size, cudaMemcpyHostToDevice);
	cudaMemcpy(d_B, h_B.data(), size, cudaMemcpyHostToDevice);
	
	dim3 threadsPerBlock(16, 16);
	dim3 numBlocks((N + 15) / 16, (N + 15) / 16);

	cudaEvent_t start, stop;
	cudaEventCreate(&start);
	cudaEventCreate(&stop);
	cudaEventRecord(start);

	gpuMatrixMul <<<numBlocks, threadsPerBlock >> > (d_A, d_B, d_C, N);

	cudaEventRecord(stop);
	cudaEventSynchronize(stop);
	float milliseconds = 0;
	cudaEventElapsedTime(&milliseconds, start, stop);
	cout << "GPU time: " << milliseconds / 1000.0 << "s" << endl;

	cudaDeviceSynchronize();

	cudaMemcpy(h_C_gpu.data(), d_C, size, cudaMemcpyDeviceToHost);

	cudaFree(d_A); cudaFree(d_B); cudaFree(d_C);

	return 0;
}

