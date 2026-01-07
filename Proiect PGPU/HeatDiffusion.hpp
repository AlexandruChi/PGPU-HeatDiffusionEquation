#ifndef __HEATDIFFUSION_HPP
#define __HEATDIFFUSION_HPP

typedef bool (*heatDiffusionFuntion)(const double* input, double* output, double* constant, double alpha, double heatCapacity, double dt, size_t iterations, unsigned int width, unsigned int height, void* parameters);
bool heatDiffusionOnGPU(const double* input, double* output, double* constant, double alpha, double heatCapacity, double dt, size_t iterations, unsigned int width, unsigned int height, void* parameters = nullptr);
bool heatDiffusionOnCPU(const double* input, double* output, double* constant, double alpha, double heatCapacity, double dt, size_t iterations, unsigned int width, unsigned int height, void* parameters = nullptr);

#endif // __HEATDIFFUSION_HPP