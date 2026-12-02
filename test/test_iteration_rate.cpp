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
    assert(!metrics.recentIterationRate());
    metrics.update(path);
    assert(metrics.sample("iterations_per_second", 0) == 4.f);
    assert(std::isnan(metrics.sample("iterations_per_second", 1)));
    assert(!metrics.recentIterationRate());
    std::ofstream(path, std::ios::app) << "3,-1\n4,nan\n5,2\n";
    metrics.update(path);
    assert(metrics.columns.at("iterations_per_second").size() == 5);
    assert(std::isnan(metrics.sample("iterations_per_second", 2)));
    assert(std::isnan(metrics.sample("iterations_per_second", 3)));
    assert(metrics.latest("iteration_time_sec") == 2.f);
    assert(metrics.latest("iterations_per_second") == 0.5f);
    assert(metrics.recentIterationRate()->count == 1);
    assert(metrics.recentIterationRate()->perSecond == 0.5);
    viewer::TrainingMetrics saved;
    saved.update(path);
    assert(saved.latest("iterations_per_second") == metrics.latest("iterations_per_second"));

    metrics.reset();
    // A resumed run with a slow first update, then 1000 half-second updates.
    std::ofstream(path) << "iteration,iteration_time_sec,total_time_sec\n"
                        << "8001,2,2\n8002,0.5,2.5\n";
    metrics.update(path);
    assert(metrics.recentIterationRate()->count == 2);
    assert(metrics.recentIterationRate()->perSecond == 2.0 / 2.5);
    std::ofstream(path, std::ios::app) << "9001,0.5,502\n";
    metrics.update(path);
    assert(metrics.recentIterationRate()->count == 1000);
    assert(metrics.recentIterationRate()->perSecond == 2.0);
    // No row at the new window boundary. Interpolate by iteration, not row number.
    std::ofstream(path, std::ios::app) << "9015,1,516\n";
    metrics.update(path);
    assert(metrics.recentIterationRate()->count == 1000);
    assert(std::abs(metrics.recentIterationRate()->perSecond - 1000.0 / 507) < 1e-9);
    std::ofstream(path, std::ios::app) << "9016,1,1\n9017,3,4\n";
    metrics.update(path);
    assert(metrics.recentIterationRate()->count == 2);
    assert(metrics.recentIterationRate()->perSecond == 0.5);
    std::filesystem::remove(path);
}
