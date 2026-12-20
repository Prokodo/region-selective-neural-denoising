#pragma once

#include <string>
#include <vector>

class Worker;

void executeWorkerCommand(Worker& worker, const std::vector<std::string>& args);
[[nodiscard]] int runWorkerProtocol(Worker& worker);
