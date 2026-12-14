#include "../tools/realtime_viewer/ResponsiveWork.h"

#include <atomic>
#include <cassert>
#include <filesystem>
#include <stdexcept>
#include <thread>

int main() {
    const auto uiThread = std::this_thread::get_id();
    std::atomic<int> pumps{0};
    std::thread::id renderThread;
    int result = 0;
    auto waitForEvents = [&] {
        renderThread = std::this_thread::get_id();
        const auto deadline = std::chrono::steady_clock::now() + std::chrono::seconds(2);
        while (pumps.load() < 3) {
            if (std::chrono::steady_clock::now() > deadline) {
                throw std::runtime_error("UI event pump stopped during renderer work");
            }
            std::this_thread::yield();
        }
    };
    auto pump = [&] {
        assert(std::this_thread::get_id() == uiThread);
        ++pumps;
    };
    viewer::runWithEventPump([&] { waitForEvents(); result = 42; }, pump);
    assert(renderThread != uiThread);
    assert(pumps >= 3);
    assert(result == 42); // Worker writes are available before presentation resumes.

    pumps = 0;
    bool propagated = false;
    try {
        viewer::runWithEventPump([&] {
            waitForEvents();
            throw std::runtime_error("render failed");
        }, pump);
    } catch (const std::runtime_error& error) {
        propagated = std::string(error.what()) == "render failed";
    }
    assert(propagated);
    assert(pumps >= 3);
    // Compilation can stay blocked while the frame loop keeps servicing work.
    std::promise<void> unblock;
    auto gate=unblock.get_future().share();
    viewer::PreviewWork worker;
    worker.start([gate] {gate.wait();});
    assert(worker.busy()&&!worker.ready());
    int uiFrames=0;
    while(uiFrames<100) {assert(!worker.ready());++uiFrames;}
    unblock.set_value();worker.finish();
    assert(!worker.busy()&&uiFrames==100);
    // All subsequent jobs reuse the same OS thread and its renderer TLS.
    std::thread::id persistentThread;
    worker.start([&] {persistentThread=std::this_thread::get_id();});worker.finish();
    assert(persistentThread!=uiThread);
    const auto count=[](const char* directory) {
        return std::distance(std::filesystem::directory_iterator(directory),std::filesystem::directory_iterator{});
    };
    const auto threads=count("/proc/self/task"),descriptors=count("/proc/self/fd");
    for(int i=0;i<2000;++i) {
        worker.start([&] {assert(std::this_thread::get_id()==persistentThread);});worker.finish();
    }
    assert(count("/proc/self/task")==threads&&count("/proc/self/fd")==descriptors);
    worker.start([] {throw std::runtime_error("persistent worker fault");});
    propagated=false;
    try {worker.finish();}catch(const std::runtime_error&) {propagated=true;}
    assert(propagated&&!worker.busy());
    worker.start([&] {assert(std::this_thread::get_id()==persistentThread);result=84;});worker.finish();
    assert(result==84);
    // Scope exit drains a submitted job and joins, including exception paths.
    std::atomic<bool> finished=false;
    {
        viewer::PreviewWork scoped;
        scoped.start([&] {finished=true;throw std::runtime_error("shutdown job fault");});
    }
    // pthread_join completes the user thread before Linux necessarily removes
    // its /proc task entry. Check bounded convergence, not that tiny race.
    const auto reapDeadline=std::chrono::steady_clock::now()+std::chrono::seconds(1);
    while(count("/proc/self/task")!=threads&&std::chrono::steady_clock::now()<reapDeadline)
        std::this_thread::yield();
    assert(finished&&count("/proc/self/task")==threads);
}
