#include "worker_protocol.h"

#include "optix_core.h"

#include <optix.h>

#include <cstddef>
#include <iostream>
#include <sstream>
#include <stdexcept>
#include <string>
#include <vector>

namespace {

constexpr std::size_t kFullArgCount = 5;
constexpr std::size_t kRegionsArgCount = 7;

std::vector<std::string> splitTabs(const std::string& line) {
    std::vector<std::string> result;
    std::istringstream stream(line);
    std::string part;
    while (std::getline(stream, part, '\t')) {
        result.push_back(part);
    }
    return result;
}

void handleFull(Worker& worker, const std::vector<std::string>& args) {
    if (args.size() != kFullArgCount) {
        throw std::runtime_error("full requires color, albedo, normal, output paths");
    }

    worker.fullFromFiles(args[1], args[2], args[3], args[4]);
    std::cout << "OK\t{\"operation\":\"full\",\"regions\":1}" << std::endl;
}

void handleRegions(Worker& worker, const std::vector<std::string>& args) {
    if (args.size() != kRegionsArgCount) {
        throw std::runtime_error("regions requires color, albedo, normal, cache, rects CSV, output paths");
    }

    const std::size_t regionCount = worker.regionsFromFiles(args[1], args[2], args[3], args[4], args[5], args[6]);
    std::cout << "OK\t{\"operation\":\"regions\",\"regions\":" << regionCount
              << ",\"overlap_pixels\":" << worker.overlap() << "}" << std::endl;
}

void printReady(const Worker& worker) {
    std::cout << "READY\t{\"device\":\"" << worker.deviceName()
              << "\",\"optix_header_version\":" << OPTIX_VERSION
              << ",\"region_overlap_pixels\":" << worker.overlap()
              << ",\"model\":\"AOV spatial\",\"guides\":[\"albedo\",\"world_normal\"]}" << std::endl;
}

} // namespace

void executeWorkerCommand(Worker& worker, const std::vector<std::string>& args) {
    if (args.empty()) {
        return;
    }

    const std::string& operation = args.front();
    if (operation == "quit") {
        return;
    }
    if (operation == "full") {
        handleFull(worker, args);
        return;
    }
    if (operation == "regions") {
        handleRegions(worker, args);
        return;
    }
    throw std::runtime_error("Unknown operation: " + operation);
}

int runWorkerProtocol(Worker& worker) {
    printReady(worker);

    std::string line;
    while (std::getline(std::cin, line)) {
        if (line == "quit") {
            break;
        }
        try {
            executeWorkerCommand(worker, splitTabs(line));
        } catch (const std::exception& error) {
            std::cout << "ERROR\t" << error.what() << std::endl;
        }
    }
    return 0;
}
