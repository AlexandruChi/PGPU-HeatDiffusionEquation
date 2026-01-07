#include "cuda_runtime.h"
#include <iostream>

namespace GPU {
	constexpr unsigned int nrOptimizations = 2;

	constexpr unsigned int KERNEL_BLOCK_SIZE_X = 32;
	constexpr unsigned int KERNEL_BLOCK_SIZE_Y = 32;

	typedef cudaError_t (*heatDiffusionWithCudaFunction)(const double* input, double* output, double* constant, double alpha, double heatCapacity, double dt, size_t iterations, unsigned int width, unsigned int height, unsigned int kernelBlockSizeX, unsigned int kernerlBlockSizeY);
	typedef std::pair<heatDiffusionWithCudaFunction, char*> heatDiffusionWithCudaFunctionInfo;

	namespace optimization0 {
		cudaError_t heatDiffusionWithCuda(const double* input, double* output, double* constant, double alpha, double heatCapacity, double dt, size_t iterations, unsigned int width, unsigned int height, unsigned int kernelBlockSizeX, unsigned int kernerlBlockSizeY);
	}

	namespace optimization1 {
		cudaError_t heatDiffusionWithCuda(const double* input, double* output, double* constant, double alpha, double heatCapacity, double dt, size_t iterations, unsigned int width, unsigned int height, unsigned int kernelBlockSizeX, unsigned int kernerlBlockSizeY);
	}

	namespace optimization2 {
		cudaError_t heatDiffusionWithCuda(const double* input, double* output, double* constant, double alpha, double heatCapacity, double dt, size_t iterations, unsigned int width, unsigned int height, unsigned int kernelBlockSizeX, unsigned int kernerlBlockSizeY);
	}

	heatDiffusionWithCudaFunctionInfo heatDiffusionWithCudaArray[nrOptimizations] = {
		{optimization0::heatDiffusionWithCuda, "no optimizations"},
		{optimization1::heatDiffusionWithCuda, "shared memory"}
		//{optimization2::heatDiffusionWithCuda, "..."}
	};
}

using namespace std;
using namespace GPU;

bool heatDiffusionOnGPU(const double* input, double* output, double* constant, double alpha, double heatCapacity, double dt, size_t iterations, unsigned int width, unsigned int height, void* parameters) {
	unsigned int kernelBlockSizeX = KERNEL_BLOCK_SIZE_X;
	unsigned int kernelBlockSizeY = KERNEL_BLOCK_SIZE_Y;
	unsigned int optimization = nrOptimizations - 1;

	if (parameters != nullptr) {
		kernelBlockSizeX = static_cast<unsigned int*>(parameters)[0];
		kernelBlockSizeY = static_cast<unsigned int*>(parameters)[1];

		if (static_cast<unsigned int*>(parameters)[2] != -1) {
			if (static_cast<unsigned int*>(parameters)[2] < nrOptimizations) {
				optimization = static_cast<unsigned int*>(parameters)[2];
			} else {
				cerr << "Optimization " << static_cast<unsigned int*>(parameters)[2] << " not implemented." << endl;
			}
		}
	}

	heatDiffusionWithCudaFunctionInfo heatDiffusionWithCuda = heatDiffusionWithCudaArray[optimization];
	cout << "Using GPU optimization " << optimization << ": " << heatDiffusionWithCuda.second << endl << endl;

	cudaError_t cudaStatus = cudaSetDevice(0);
	if (cudaStatus != cudaSuccess) {
		cerr << "cudaSetDevice failed! Do you have a CUDA-capable GPU installed?" << endl;
		return false;
	}

	cudaStatus = heatDiffusionWithCuda.first(input, output, constant, alpha, heatCapacity, dt, iterations, width, height, kernelBlockSizeX, kernelBlockSizeY);
	if (cudaStatus != cudaSuccess) {
		cerr << "heatDiffusionWithCuda failed!" << endl;
		return false;
	}

	cudaStatus = cudaDeviceReset();
	if (cudaStatus != cudaSuccess) {
		cerr << "cudaDeviceReset failed!" << endl;
		return false;
	}

	return true;
}