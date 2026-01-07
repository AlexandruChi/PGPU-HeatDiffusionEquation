#include <iostream>
#include <string>

#include "Parameters.hpp"

using namespace std;

static void printHelp() {
	std::cout <<
		"Usage:\n"
		"  app [flags]\n\n"
		"Backends:\n"
		"  CPU     Run simulation on single threaded CPU\n"
		"  GPU     Run simulation on GPU using CUDA\n\n"
		"Optimisations:\n"
		"  0       No optimisations\n"
		"  1       ...\n"
		"  2       ...\n\n"
		"Flags:\n"
		"  -h, --help\n"
		"  -b, --backend        <backend>    Select simulation backend           Default: GPU\n"
		"  -i, --input          <path>       Input file\n"
		"  -o, --output         <path>       Output file\n"
		"  -w, --constant       <path>       Constant heat source file\n"
		"  -x, --width          <uint>       Grid width (number of cells)        Default: 5\n"
		"  -y, --height         <uint>       Grid height (number of cells)       Default: 5\n"
		"  -t, --time           <seconds>    Total simulation time               Default: 10\n"
		"  -a, --ambient        <deg C>      Ambient temperature (Celsius)       Default: 0\n"
		"  -r, --ratio          <number>     Stability ratio target              Default: 0.1\n"
		"  -d, --maxdt          <seconds>    Maximum timestep size               Default: 0.1\n"
		"      --size           <metres>     Cell size (edge length in metres)   Default: 1\n"
		"      --thickness      <metres>     Cell thickness (metres)             Default: 1\n"
		"      --density        <kg/m^3>     Material density                    Default: 1\n"
		"      --specific       <J/(kg*K)>   Specific heat capacity              Default: 1\n"
		"      --conductivity   <W/(m*K)>    Thermal conductivity                Default: 1\n"
		"      --kernelx        <uint>       GPU kernel block size x             Default: 32\n"
		"      --kernely        <uint>       GPU kernel block size y             Default: 32\n"
		"      --optimization   <uint>       Optimization for GPU"
		"      --no-output                   No output (for benchmarking)\n\n"
		"Value format:\n"
		"  -i FILE   -i=FILE   -iFILE   --input=FILE   --input FILE\n\n"
		"Notes:\n"
		"  If no constant file is provided, one heat source and one cooler are places by default\n"
		"  If no input file is provided, input temperature is set to ambient\n"
		"  If no output file is provided, output is printed to the console\n"
		"  If no optimization is specified, the highest available is used\n"
		"  All parameters have type double unless specified otherwise.\n"
		"  Last occurrence of a flag overrides previous.\n\n";
}

template<typename T>
static bool readAndConvert(int& i, int argc, char* argv[], const std::string& argToken, T& destination, const char* name) {
	throw logic_error("Unsupported type for readAndConvert");
}

static bool extractValueToken(int& i, int argc, char* argv[], const string& argToken, string& out);
static bool convertString(const string& raw, string& out);
static bool convertUnsigned(const string& raw, unsigned int& out);
static bool convertDouble(const string& raw, double& out);

template<>
bool readAndConvert<string>(int& i, int argc, char* argv[], const string& argToken, string& destination, const char* name) {
	string raw;
	if (!extractValueToken(i, argc, argv, argToken, raw)) return false;
	if (!convertString(raw, destination)) {
		cerr << "Failed to parse " << name << " from: " << raw << endl;
		return false;
	}
	return true;
}

template<>
bool readAndConvert<unsigned int>(int& i, int argc, char* argv[], const string& argToken, unsigned int& destination, const char* name) {
	string raw;
	if (!extractValueToken(i, argc, argv, argToken, raw)) return false;
	if (!convertUnsigned(raw, destination)) {
		cerr << "Failed to parse " << name << " from: " << raw << endl;
		return false;
	}
	return true;
}

template<>
bool readAndConvert<double>(int& i, int argc, char* argv[], const string& argToken, double& destination, const char* name) {
	string raw;
	if (!extractValueToken(i, argc, argv, argToken, raw)) return false;
	if (!convertDouble(raw, destination)) {
		cerr << "Failed to parse " << name << " from: " << raw << endl;
		return false;
	}
	return true;
}

static bool matchesShort(const std::string& arg, char flag);
static bool matchesLong(const std::string& arg, const char* longName);

bool parseArguments(int argc, char* argv[], CellParameters& cellParameters, SimulationParameters& simulationParameters, SimulationSources& simulationSources, GPUParameters& gpuParameters, string& backend, bool& noOutput, int& ret) {
	ret = 1;

	if (argc < 2) {
		cout << "Run with -h or --help for usage information." << endl << endl;
		return true;
	}

	for (int i = 1; i < argc; i++) {
		string arg = argv[i];
		if (arg.empty()) {
			continue;
		}

		if (arg[0] != '-') {
			cerr << "Invalid argument: " << arg << endl;
			return false;
		}

		if (matchesShort(arg, 'h') || matchesLong(arg, "help")) {
			printHelp();
			ret = 0;

			return false;
		} else if (matchesShort(arg, 'i') || matchesLong(arg, "input")) {
			if (!readAndConvert(i, argc, argv, arg, simulationSources.inputFile, "input file")) {
				return false;
			}
		} else if (matchesShort(arg, 'o') || matchesLong(arg, "output")) {
			if (!readAndConvert(i, argc, argv, arg, simulationSources.outputFile, "output file")) {
				return false;
			}
		} else if (matchesShort(arg, 'w') || matchesLong(arg, "constant")) {
			if (!readAndConvert(i, argc, argv, arg, simulationSources.constantFile, "constant file")) {
				return false;
			}
		} else if (matchesShort(arg, 'x') || matchesLong(arg, "width")) {
			if (!readAndConvert(i, argc, argv, arg, simulationParameters.width, "matrix width")) {
				return false;
			}
		} else if (matchesShort(arg, 'y') || matchesLong(arg, "height")) {
			if (!readAndConvert(i, argc, argv, arg, simulationParameters.height, "matrix width")) {
				return false;
			}
		} else if (matchesShort(arg, 't') || matchesLong(arg, "time")) {
			if (!readAndConvert(i, argc, argv, arg, simulationParameters.simulationTime, "simulation time")) {
				return false;
			}
		} else if (matchesShort(arg, 'a') || matchesLong(arg, "ambient")) {
			if (!readAndConvert(i, argc, argv, arg, simulationParameters.ambientTemperature, "ambient temperature")) {
				return false;
			}
		} else if (matchesShort(arg, 'r') || matchesLong(arg, "ratio")) {
			if (!readAndConvert(i, argc, argv, arg, simulationParameters.targetRatio, "stability factor")) {
				return false;
			}
		} else if (matchesShort(arg, 'd') || matchesLong(arg, "maxdt")) {
			if (!readAndConvert(i, argc, argv, arg, simulationParameters.maxDt, "max dt")) {
				return false;
			}
		} else if (matchesLong(arg, "size")) {
			if (!readAndConvert(i, argc, argv, arg, cellParameters.cellSize, "cell size")) {
				return false;
			}
		} else if (matchesLong(arg, "thickness")) {
			if (!readAndConvert(i, argc, argv, arg, cellParameters.cellThickness, "cell thickness")) {
				return false;
			}
		} else if (matchesLong(arg, "density")) {
			if (!readAndConvert(i, argc, argv, arg, cellParameters.cellDensity, "cell density")) {
				return false;
			}
		} else if (matchesLong(arg, "specific")) {
			if (!readAndConvert(i, argc, argv, arg, cellParameters.cellSpecificHeat, "cell specific heat")) {
				return false;
			}
		} else if (matchesLong(arg, "conductivity")) {
			if (!readAndConvert(i, argc, argv, arg, cellParameters.cellConductivity, "cell conductivity")) {
				return false;
			}
		} else if (matchesLong(arg, "kernelx")) {
			if (!readAndConvert(i, argc, argv, arg, gpuParameters.kernelBlockSizeX, "GPU kernel block size x")) {
				return false;
			}
		} else if (matchesLong(arg, "kernely")) {
			if (!readAndConvert(i, argc, argv, arg, gpuParameters.kernelBlockSizeY, "GPU kernel block size y")) {
				return false;
			}
		} else if (matchesShort(arg, 'b') || matchesLong(arg, "backend")) {
			if (!readAndConvert(i, argc, argv, arg, backend, "backend")) {
				return false;
			}
		} else if (matchesLong(arg, "optimization")) {
			if (!readAndConvert(i, argc, argv, arg, gpuParameters.optimization, "GPU optimization")) {
				return false;
			}
		} else if (matchesLong(arg, "no-output")) {
			noOutput = true;
		} else {
			cerr << "Unknown argument: " << arg << endl;
			return false;
		}
	}

	ret = 0;
	return true;
}

static bool matchesShort(const std::string& arg, char flag) {
	if (arg.size() < 2 || arg[0] != '-' || arg[1] == '-') {
		return false;
	}

	if (arg[1] != flag) {
		return false;
	}

	return true;
}

static bool matchesLong(const std::string& arg, const char* longName) {
	if (arg.rfind("--", 0) != 0) {
		return false;
	}

	size_t nameLen = std::strlen(longName);
	if (arg.compare(2, nameLen, longName) != 0) {
		return false;
	}

	if (arg.size() == 2 + nameLen) {
		return true;
	}

	if (arg[2 + nameLen] == '=') {
		return true;
	}

	return false;
}

static bool extractValueToken(int& i, int argc, char* argv[], const string& argToken, string& out) {
	size_t pos = argToken.find('=');
	if (pos != string::npos) {
		out = argToken.substr(pos + 1);
		return true;
	}

	if (argToken.size() > 2 && argToken[0] == '-' && argToken[1] != '-') {
		out = argToken.substr(2);
		return true;
	}

	if (i + 1 >= argc) {
		cerr << "Missing value after flag: " << argToken << endl;
		return false;
	}
	out = argv[++i];
	return true;
}

static bool convertString(const string& raw, string& out) {
	out = raw;
	return true;
}

static bool convertUnsigned(const string& raw, unsigned int& out) {
	try {
		size_t pos = 0;
		unsigned long v = stoul(raw, &pos);
		if (pos != raw.size()) {
			cerr << "Invalid unsigned int (trailing chars): " << raw << endl;
			return false;
		}
		if (v > numeric_limits<unsigned int>::max()) {
			cerr << "Value out of range for unsigned int: " << raw << endl;
			return false;
		}
		out = static_cast<unsigned int>(v);
		return true;
	} catch (const exception& e) {
		cerr << "Invalid unsigned int (" << e.what() << "): " << raw << endl;
		return false;
	}
}

static bool convertDouble(const string& raw, double& out) {
	try {
		size_t pos = 0;
		out = stod(raw, &pos);
		if (pos != raw.size()) {
			cerr << "Invalid double (trailing chars): " << raw << endl;
			return false;
		}
		return true;
	} catch (const exception& e) {
		cerr << "Invalid double (" << e.what() << "): " << raw << endl;
		return false;
	}
}
