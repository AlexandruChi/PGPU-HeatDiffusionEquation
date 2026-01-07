#ifndef __PARAMETERS_HPP
#define __PARAMETERS_HPP

#include <string>

struct CellParameters {
	double cellSize = 1;					// in metres						--size
	double cellThickness = 1;				// in metres						--thickness
	double cellDensity = 1;					// in kg/m^3						--density
	double cellSpecificHeat = 1;			// in J/(kg*K)						--specific
	double cellConductivity = 1;			// in W/(m*K)						--conductivity
};

struct SimulationParameters {
	unsigned int width = 5;					// nr cells						-x	--width	
	unsigned int height = 5;				// nr cells						-y	--height
	double ambientTemperature = 0;			// in Celsius					-a	--ambient
	double simulationTime = 10;				// in seconds					-t	--time
	double targetRatio = 0.1;				// stability factor				-r	--ratio
	double maxDt = 0.1;						// in seconds					-d	--maxdt
};

struct SimulationSources {
	std::string constantFile = "";			// file for constant matrix		-w	--constant
	std::string inputFile = "";				// file for input matrix		-i	--input
	std::string outputFile = "";			// file for output matrix		-o	--output
};

struct GPUParameters {
	unsigned int kernelBlockSizeX = 32;		// GPU kernel block size x			--kernelx
	unsigned int kernelBlockSizeY = 32;		// GPU kernel block size y			--kernely
	unsigned int optimization = -1;			// GPU optimization					--optimization
};

#endif // __PARAMETERS_HPP