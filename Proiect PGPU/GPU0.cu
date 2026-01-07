#include "cuda_runtime.h"
#include "device_launch_parameters.h"

#include <iostream>
#include <chrono>

#include "Values.hpp"

#ifndef __INTELLISENSE__
#define CUDA_KERNEL(...) <<< __VA_ARGS__ >>>
#else
#define CUDA_KERNEL(...)
#endif // !__INTELISENSE__

using namespace std;

namespace GPU {
	/* No optimisations */
	namespace optimization0 {
		cudaError_t heatDiffusionWithCuda(const double* input, double* output, double* constant, double alpha, double heatCapacity, double dt, size_t iterations, unsigned int width, unsigned int height, unsigned int kernelBlockSizeX, unsigned int kernerlBlockSizeY);

		__device__ double heatDiffusionIteration(const double* matrix, double* constant, double alpha, double heatCapacity, double dt, unsigned int x, unsigned int y, unsigned int width, unsigned int height);
		__device__ double discreteLaplacian(const double* matrix, unsigned int x, unsigned int y, unsigned int width, unsigned int height);

		__global__ void heatDiffusion(double* input, double* output, double* constant, double alpha, double heatCapacity, double dt, unsigned int width, unsigned int height) {
			unsigned int x = blockIdx.x * blockDim.x + threadIdx.x;
			unsigned int y = blockIdx.y * blockDim.y + threadIdx.y;

			if (x < width && y < height) {
				output[y * width + x] = heatDiffusionIteration(input, constant, alpha, heatCapacity, dt, x, y, width, height);

				if (output[y * width + x] < minVal) {
					output[y * width + x] = minVal;
				} else if (output[y * width + x] > maxVal) {
					output[y * width + x] = maxVal;
				}
			}
		}

		__device__ double heatDiffusionIteration(const double* matrix, double* constant, double alpha, double heatCapacity, double dt, unsigned int x, unsigned int y, unsigned int width, unsigned int height) {
			double laplacian = discreteLaplacian(matrix, x, y, width, height);
			double center = matrix[y * width + x];
			double heating = constant[y * width + x] / heatCapacity;

			return center + alpha * dt * laplacian + heating * dt;
		}

		__device__ double discreteLaplacian(const double* matrix, unsigned int x, unsigned int y, unsigned int width, unsigned int height) {
			double center = matrix[y * width + x];
			double left = (x > 0) ? matrix[y * width + x - 1] : center;
			double right = (x < width - 1) ? matrix[y * width + x + 1] : center;
			double up = (y > 0) ? matrix[(y - 1) * width + x] : center;
			double down = (y < height - 1) ? matrix[(y + 1) * width + x] : center;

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
				heatDiffusion CUDA_KERNEL(gridDim, blockDim) (dev_input, dev_output, dev_constant, alpha, heatCapacity, dt, width, height);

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
