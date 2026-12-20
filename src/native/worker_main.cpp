#include "optix_core.h"
#include "worker_protocol.h"

#include <cstddef>
#include <iostream>
#include <stdexcept>
#include <string>

namespace {

constexpr unsigned kDefaultTileSize = 160;
constexpr int kInitFailureExitCode = 2;

struct Options {
    unsigned width = 0;
    unsigned height = 0;
    unsigned tileWidth = kDefaultTileSize;
    unsigned tileHeight = kDefaultTileSize;
    bool server = false;
};

unsigned parseUnsigned(const char* text) {
    return static_cast<unsigned>(std::stoul(text));
}

Options parseArguments(int argc, char** argv) {
    Options options;

    for (int i = 1; i < argc; ++i) {
        const std::string arg(argv[i]);
        const bool hasValue = i + 1 < argc;
        if (arg == "--server") {
            options.server = true;
        } else if (arg == "--width" && hasValue) {
            options.width = parseUnsigned(argv[++i]);
        } else if (arg == "--height" && hasValue) {
            options.height = parseUnsigned(argv[++i]);
        } else if (arg == "--tile-width" && hasValue) {
            options.tileWidth = parseUnsigned(argv[++i]);
        } else if (arg == "--tile-height" && hasValue) {
            options.tileHeight = parseUnsigned(argv[++i]);
        } else {
            throw std::runtime_error("Unknown or incomplete argument: " + arg);
        }
    }

    if (!options.server) {
        throw std::runtime_error("Use --server to start the persistent line-protocol worker");
    }
    return options;
}

}

int main(int argc, char** argv) {
    try {
        const Options options = parseArguments(argc, argv);
        Worker worker(options.width, options.height, options.tileWidth, options.tileHeight);
        return runWorkerProtocol(worker);
    } catch (const std::exception& error) {
        std::cerr << "OptiX backend initialization failed: " << error.what() << '\n';
        return kInitFailureExitCode;
    }
}
