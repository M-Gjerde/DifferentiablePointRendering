#include "TrainingMetrics.h"
#include <cassert>
#include <fstream>

// Pass a temporary CSV path. Check incremental updates as well as saved histories.
int main(int argc, char** argv) {
    assert(argc == 2);
    const std::filesystem::path path(argv[1]);
    if (std::filesystem::exists(path)) return 1;
    std::ofstream(path) << "iteration,iteration_time_sec\n1,0.25\n2,0\n";
    viewer::TrainingMetrics metrics;
    metrics.update(path);
    assert(metrics.sample("iterations_per_second", 0) == 4.f);
    assert(std::isnan(metrics.sample("iterations_per_second", 1)));
    std::ofstream(path, std::ios::app) << "3,-1\n4,nan\n5,2\n";
    metrics.update(path);
    assert(metrics.columns.at("iterations_per_second").size() == 5);
    assert(std::isnan(metrics.sample("iterations_per_second", 2)));
    assert(std::isnan(metrics.sample("iterations_per_second", 3)));
    assert(metrics.latest("iteration_time_sec") == 2.f);
    assert(metrics.latest("iterations_per_second") == 0.5f);
    viewer::TrainingMetrics saved;
    saved.update(path);
    assert(saved.latest("iterations_per_second") == metrics.latest("iterations_per_second"));
    std::filesystem::remove(path);
}
