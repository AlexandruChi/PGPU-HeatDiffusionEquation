#include <iostream>
#include <chrono>

#include "Values.hpp"

namespace CPU {
	double heatDiffusionIteration(const double* matrix, double* constant, double alpha, double heatCapacity, double dt, unsigned int x, unsigned int y, unsigned int width, unsigned int height);
	double discreteLaplacian(const double* matrix, unsigned int x, unsigned int y, unsigned int width, unsigned int height);

	void heatDiffusion(double* input, double* output, double* constant, double alpha, double heatCapacity, double dt, unsigned int width, unsigned int height) {
		for (unsigned long long y = 0; y < height; y++) {
			for (unsigned long long x = 0; x < width; x++) {
				output[y * width + x] = heatDiffusionIteration(input, constant, alpha, heatCapacity, dt, static_cast<unsigned int>(x), static_cast<unsigned int>(y), width, height);

				if (output[y * width + x] < minVal) {
					output[y * width + x] = minVal;
				} else if (output[y * width + x] > maxVal) {
					output[y * width + x] = maxVal;
				}
			}
		}
	}

	double heatDiffusionIteration(const double* matrix, double* constant, double alpha, double heatCapacity, double dt, unsigned int x, unsigned int y, unsigned int width, unsigned int height) {
		double laplacian = discreteLaplacian(matrix, x, y, width, height);
		double center = matrix[y * width + x];
		double heating = constant[y * width + x] / heatCapacity;

		return center + alpha * dt * laplacian + heating * dt;
	}

	double discreteLaplacian(const double* matrix, unsigned int x, unsigned int y, unsigned int width, unsigned int height) {
		double center = matrix[y * width + x];
		double left = (x > 0) ? matrix[y * width + x - 1] : center;
		double right = (x < width - 1) ? matrix[y * width + x + 1] : center;
		double up = (y > 0) ? matrix[(y - 1) * width + x] : center;
		double down = (y < height - 1) ? matrix[(y + 1) * width + x] : center;

		return (left + right + up + down - 4 * center);
	}
}

using namespace std;
using namespace CPU;

bool heatDiffusionOnCPU(const double* input, double* output, double* constant, double alpha, double heatCapacity, double dt, size_t iterations, unsigned int width, unsigned int height, void* parameters) {
	using namespace std::chrono;

	double* temp = new double[width * height];
	memcpy(temp, input, sizeof(double) * width * height);

	nanoseconds total_ns;

	steady_clock::time_point start;
	steady_clock::time_point end;

	start = steady_clock::now();

	for (size_t i = iterations; i > 0; i--) {
		heatDiffusion(temp, output, constant, alpha, heatCapacity, dt, width, height);
		std::swap(temp, output);
	}

	std::swap(temp, output);

	end = steady_clock::now();

	total_ns = duration_cast<nanoseconds>(end - start);

	cout << "Total Time CPU: " << total_ns.count() / 1.0e6 << " ms" << endl;
	cout << endl;

	return true;
}
