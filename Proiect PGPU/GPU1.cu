#include "cuda_runtime.h"
#include "device_launch_parameters.h"

#include <iostream>
#include <chrono>

#include "Values.hpp"

#ifndef __INTELLISENSE__
#define CUDA_KERNEL(...) <<< __VA_ARGS__ >>>
#define __syncthreads() __syncthreads()
#else
#define CUDA_KERNEL(...)
#define __syncthreads()
#endif // !__INTELISENSE__

using namespace std;

namespace GPU {
	/* Shared memory */
	namespace optimization1 {
		cudaError_t heatDiffusionWithCuda(const double* input, double* output, double* constant, double alpha, double heatCapacity, double dt, size_t iterations, unsigned int width, unsigned int height, unsigned int kernelBlockSizeX, unsigned int kernerlBlockSizeY);

		__device__ double heatDiffusionIteration(const double* matrix, double constant, double alpha, double heatCapacity, double dt, unsigned int x, unsigned int y, unsigned int width);
		__device__ double discreteLaplacian(const double* matrix, unsigned int x, unsigned int y, unsigned int width);

		__global__ void heatDiffusion(double* input, double* output, double* constant, double alpha, double heatCapacity, double dt, unsigned int width, unsigned int height) {
			extern __shared__ double shared[];

			unsigned int sharedWidth = blockDim.x + 2;
			
			double* inputShared = shared;

			unsigned int x = blockIdx.x * blockDim.x + threadIdx.x;
			unsigned int y = blockIdx.y * blockDim.y + threadIdx.y;

			unsigned int localX = threadIdx.x + 1;
			unsigned int localY = threadIdx.y + 1;

			double constantVal = constant[y * width + x];

			// Copy input to shared memory and pad borders
			if (x < width && y < height) {
				inputShared[localY * sharedWidth + localX] = input[y * width + x];

				if (x == 0) {
					inputShared[localY * sharedWidth + 0] = input[y * width + x];
				} else if (x == width - 1) {
					inputShared[localY * sharedWidth + (localX + 1)] = input[y * width + x];
				} else if (localX == 1) {
					inputShared[localY * sharedWidth + 0] = input[y * width + (x - 1)];
				} else if (localX == blockDim.x) {
					inputShared[localY * sharedWidth + (localX + 1)] = input[y * width + (x + 1)];
				}

				if (y == 0) {
					inputShared[0 * sharedWidth + localX] = input[y * width + x];
				} else if (y == height - 1) {
					inputShared[(localY + 1) * sharedWidth + localX] = input[y * width + x];
				} else if (localY == 1) {
					inputShared[0 * sharedWidth + localX] = input[(y - 1) * width + x];
				} else if (localY == blockDim.y) {
					inputShared[(localY + 1) * sharedWidth + localX] = input[(y + 1) * width + x];
				}
			}

			__syncthreads();

			if (x < width && y < height) {
				double out = heatDiffusionIteration(inputShared, constantVal, alpha, heatCapacity, dt, localX, localY, sharedWidth);

				if (out < minVal) {
					out = minVal;
				} else if (out > maxVal) {
					out = maxVal;
				}

				output[y * width + x] = out;
			}
		}

		__device__ double heatDiffusionIteration(const double* matrix, double constant, double alpha, double heatCapacity, double dt, unsigned int x, unsigned int y, unsigned int width) {
			double laplacian = discreteLaplacian(matrix, x, y, width);
			double center = matrix[y * width + x];
			double heating = constant / heatCapacity;

			return center + alpha * dt * laplacian + heating * dt;
		}

		__device__ double discreteLaplacian(const double* matrix, unsigned int x, unsigned int y, unsigned int width) {
			double center = matrix[y * width + x];
			double left = matrix[y * width + x - 1];
			double right = matrix[y * width + x + 1];
			double up = matrix[(y - 1) * width + x];
			double down = matrix[(y + 1) * width + x];

			return (left + right + up + down - 4 * center);
		}

		cudaError_t heatDiffusionWithCuda(const double* input, double* output, double* constant, double alpha, double heatCapacity, double dt, size_t iterations, unsigned int width, unsigned int height, unsigned int kernelBlockSizeX, unsigned int kernerlBlockSizeY) {
			using namespace std::chrono;

			double* dev_input = 0;
			double* dev_output = 0;
			double* dev_constant = 0;
			cudaError_t cudaStatus;

			nanoseconds transfere_h2d_ns;
			nanoseconds execution_ns;
			nanoseconds transfere_d2h_ns;
			nanoseconds total_ns;

			steady_clock::time_point start_transfere_h2d;
			steady_clock::time_point end_transfere_h2d;
			steady_clock::time_point start_transfere_d2h;
			steady_clock::time_point end_transfere_d2h;

			dim3 blockDim(kernelBlockSizeX, kernerlBlockSizeY);
			dim3 gridDim(
				(width + blockDim.x - 1) / blockDim.x,
				(height + blockDim.y - 1) / blockDim.y
			);

			size_t sharedMemSize = (static_cast<unsigned long long>(blockDim.x) + 2) * (static_cast<unsigned long long>(blockDim.y) + 2) * sizeof(double);

			cudaStatus = cudaMalloc((void**)&dev_input, static_cast<unsigned long long>(width) * height * sizeof(double));
			if (cudaStatus != cudaSuccess) {
				cerr << "cudaMalloc failed!" << endl;
				goto Error;
			}

			cudaStatus = cudaMalloc((void**)&dev_output, static_cast<unsigned long long>(width) * height * sizeof(double));
			if (cudaStatus != cudaSuccess) {
				cerr << "cudaMalloc failed!" << endl;
				goto Error;
			}

			cudaStatus = cudaMalloc((void**)&dev_constant, static_cast<unsigned long long>(width) * height * sizeof(double));
			if (cudaStatus != cudaSuccess) {
				cerr << "cudaMalloc failed!" << endl;
				goto Error;
			}

			start_transfere_h2d = steady_clock::now();

			cudaStatus = cudaMemcpy(dev_input, input, static_cast<unsigned long long>(width) * height * sizeof(double), cudaMemcpyHostToDevice);
			if (cudaStatus != cudaSuccess) {
				cerr << "cudaMemcpy failed!" << endl;
				goto Error;
			}

			cudaStatus = cudaMemcpy(dev_constant, constant, static_cast<unsigned long long>(width) * height * sizeof(double), cudaMemcpyHostToDevice);
			if (cudaStatus != cudaSuccess) {
				cerr << "cudaMemcpy failed!" << endl;
				goto Error;
			}

			end_transfere_h2d = steady_clock::now();

			for (size_t i = iterations; i > 0; i--) {
				heatDiffusion CUDA_KERNEL(gridDim, blockDim, sharedMemSize) (dev_input, dev_output, dev_constant, alpha, heatCapacity, dt, width, height);

				cudaStatus = cudaGetLastError();
				if (cudaStatus != cudaSuccess) {
					cerr << "heatDiffusion launch failed: " << cudaGetErrorString(cudaStatus) << endl;
					goto Error;
				}

				cudaStatus = cudaDeviceSynchronize();
				if (cudaStatus != cudaSuccess) {
					cerr << "cudaDeviceSynchronize returned error code " << cudaStatus << " after launching heatDiffusion!" << endl;
					goto Error;
				}

				std::swap(dev_input, dev_output);
			}

			swap(dev_input, dev_output);

			start_transfere_d2h = steady_clock::now();

			cudaStatus = cudaMemcpy(output, dev_output, static_cast<unsigned long long>(width) * height * sizeof(double), cudaMemcpyDeviceToHost);
			if (cudaStatus != cudaSuccess) {
				cerr << "cudaMemcpy failed!" << endl;
				goto Error;
			}

			end_transfere_d2h = steady_clock::now();

			transfere_h2d_ns = duration_cast<nanoseconds>(end_transfere_h2d - start_transfere_h2d);
			execution_ns = duration_cast<nanoseconds>(start_transfere_d2h - end_transfere_h2d);
			transfere_d2h_ns = duration_cast<nanoseconds>(end_transfere_d2h - start_transfere_d2h);
			total_ns = duration_cast<nanoseconds>(end_transfere_d2h - start_transfere_h2d);

			cout << "Time - Host to Device: " << transfere_h2d_ns.count() / 1.0e6 << " ms" << endl;
			cout << "Time - Kernel Runtime: " << execution_ns.count() / 1.0e6 << " ms" << endl;
			cout << "Time - Device to Host: " << transfere_d2h_ns.count() / 1.0e6 << " ms" << endl;
			cout << endl;

			cout << "Total Time GPU: " << total_ns.count() / 1.0e6 << " ms" << endl;
			cout << endl;

		Error:
			cudaFree(dev_input);
			cudaFree(dev_output);
			cudaFree(dev_constant);

			return cudaStatus;
		}
	}
}
