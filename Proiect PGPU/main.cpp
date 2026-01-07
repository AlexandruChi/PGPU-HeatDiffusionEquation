#include <iostream>
#include <fstream>
#include <string>

#include "Parameters.hpp"
#include "HeatDiffusion.hpp"

bool parseArguments(int argc, char* argv[], CellParameters& cellParameters, SimulationParameters& simulationParameters, SimulationSources& simulationSources, GPUParameters& gpuParameters, std::string& backend, bool& noOutput, int& ret);

using namespace std;

int main(int argc, char* argv[]) {
	heatDiffusionFuntion heatDiffusion = nullptr;
	CellParameters cellParameters;
	SimulationParameters simulationParameters;
	SimulationSources simulationSources;
	GPUParameters gpuParameters;
	string backend = "GPU";
	bool noOutput = false;

	int ret;
	if (!parseArguments(argc, argv, cellParameters, simulationParameters, simulationSources, gpuParameters, backend, noOutput, ret)) {
		return ret;
	}

	if (backend == "CPU") {
		heatDiffusion = heatDiffusionOnCPU;
	} else if (backend == "GPU") {
		heatDiffusion = heatDiffusionOnGPU;
	} else {
		cerr << "Unknown backend: " << backend << endl;
		return 1;
	}

	if (heatDiffusion == nullptr) {
		cerr << "Backend not implemented" << endl;
		return 1;
	}

	double cellAlpha = cellParameters.cellConductivity / (cellParameters.cellDensity * cellParameters.cellSpecificHeat);
	double cellVolume = cellParameters.cellSize * cellParameters.cellSize * cellParameters.cellThickness;
	double cellMass = cellParameters.cellDensity * cellVolume;
	double cellHeatCapacity = cellMass * cellParameters.cellSpecificHeat;

	double* constant = new double[simulationParameters.width * simulationParameters.height];
	double* input = new double[simulationParameters.height * simulationParameters.height];
	double* output = new double[simulationParameters.height * simulationParameters.height];

	if (constant == nullptr || input == nullptr || output == nullptr) {
		if (constant != nullptr) {
			delete[] constant;
			constant = nullptr;
		}

		if (input != nullptr) {
			delete[] input;
			input = nullptr;
		}

		if (output != nullptr) {
			delete[] output;
			output = nullptr;
		}

		cerr << "Could not allocate memory for simulation data!" << endl;
		return 1;
	}

	for (unsigned long long i = 0; i < simulationParameters.height; ++i) {
		for (unsigned long long j = 0; j < simulationParameters.width; ++j) {
			constant[i * simulationParameters.width + j] = 0;
		}
	}

	if (simulationSources.constantFile.empty()) {
		constant[static_cast<unsigned int>(0.25 * simulationParameters.height) * simulationParameters.width + static_cast<unsigned int>(0.25 * simulationParameters.width)] = 1;
		constant[static_cast<unsigned int>(0.75 * simulationParameters.height) * simulationParameters.width + static_cast<unsigned int>(0.75 * simulationParameters.width)] = -1;
	} else {
		fstream constantFile(simulationSources.constantFile, ios::in);
		if (!constantFile.is_open()) {
			cerr << "Could not open constant file: " << simulationSources.constantFile << endl;
			return 1;
		}

		size_t line = 0;
		unsigned int i, j;
		double val;

		while (true) {
			line++;

			if (!(constantFile >> i)) {
				if (constantFile.eof()) {
					break;
				}

				cerr << "Error reading row at line " << line << " from constant file " << simulationSources.constantFile << endl;
				return 1;
			}

			if (!(constantFile >> j)) {
				cerr << "Error reading column at line " << line << " from constant file " << simulationSources.constantFile << endl;
				return 1;
			}

			if (!(constantFile >> val)) {
				cerr << "Error reading value at line " << line << " from constant file " << simulationSources.constantFile << endl;
				return 1;
			}

			if (i >= simulationParameters.height || j >= simulationParameters.width) {
				cerr << "Invalid constant matrix entry: row " << i << " column " << j << " is out of bounds." << endl;
				constantFile.close();
				return 1;
			}

			constant[i * simulationParameters.width + j] = val;
		}

		constantFile.close();
	}

	if (simulationSources.inputFile.empty()) {
		for (unsigned long long i = 0; i < simulationParameters.height; ++i) {
			for (unsigned long long j = 0; j < simulationParameters.width; ++j) {
				input[i * simulationParameters.width + j] = simulationParameters.ambientTemperature;
			}
		}
	} else {
		fstream inputFile(simulationSources.inputFile, ios::in);
		if (!inputFile.is_open()) {
			cerr << "Could not open input file: " << simulationSources.inputFile << endl;
			return 1;
		}

		for (unsigned long long i = 0; i < simulationParameters.height; ++i) {
			for (unsigned long long j = 0; j < simulationParameters.width; ++j) {
				if (!(inputFile >> input[i * simulationParameters.width + j])) {
					cerr << "Error reading row " << i << " column " << j << " from input file " << simulationSources.inputFile << endl;
					inputFile.close();
					return 1;
				}
			}
		}

		double extra;
		if (inputFile >> extra) {
			cerr << "Input file " << simulationSources.inputFile << " has more data than expected." << endl;
			inputFile.close();
			return 1;
		}

		inputFile.close();
	}

	double dt = std::min(simulationParameters.targetRatio * cellParameters.cellSize * cellParameters.cellSize / cellAlpha, simulationParameters.maxDt);
	size_t iterations = (size_t)(simulationParameters.simulationTime / dt);

	cout << "Running on " << backend << ": " << simulationParameters.height << "X" << simulationParameters.width << " simulation for " << simulationParameters.simulationTime << " seconds using " << iterations << " iterations with dt = " << dt << endl << endl;

	if (!heatDiffusion(input, output, constant, cellAlpha, cellHeatCapacity, dt, iterations, simulationParameters.width, simulationParameters.height, &gpuParameters)) {
		return 1;
	}

	if (!noOutput) {
		if (simulationSources.outputFile.empty()) {
			for (unsigned long long i = 0; i < simulationParameters.height; ++i) {
				for (unsigned long long j = 0; j < simulationParameters.width; ++j) {
					cout << output[i * simulationParameters.width + j] << " ";
				}

				cout << endl;
			}
		} else {
			fstream outputFile(simulationSources.outputFile, ios::out);
			if (!outputFile.is_open()) {
				cerr << "Could not open output file: " << simulationSources.outputFile << endl;
				return 1;
			}

			for (unsigned long long i = 0; i < simulationParameters.height; ++i) {
				for (unsigned long long j = 0; j < simulationParameters.width; ++j) {
					outputFile << output[i * simulationParameters.width + j] << " ";
				}
				outputFile << endl;
			}

			outputFile.close();

			cout << "Output written to " << simulationSources.outputFile << endl;
		}
	}

	if (constant != nullptr) {
		delete[] constant;
		constant = nullptr;
	}

	if (input != nullptr) {
		delete[] input;
		input = nullptr;
	}

	if (output != nullptr) {
		delete[] output;
		output = nullptr;
	}

	return 0;
}
