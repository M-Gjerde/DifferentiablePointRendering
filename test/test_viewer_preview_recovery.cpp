#include "tools/realtime_viewer/ResponsiveWork.h"
#include <cassert>
#include <iostream>
#include <string>
#include <thread>

int main() {
    using namespace std::chrono_literals;
    using Recovery=viewer::PreviewRecovery;
    const auto epoch=Recovery::Clock::time_point{}+1s;
    viewer::PreviewWork worker;
    Recovery recovery;
    std::string published="last good image";
    int attempts=0;
    const auto attempt=[&](bool injectFailure,Recovery::Clock::time_point now) {
        assert(recovery.dispatchAllowed(now));
        std::string candidate;
        worker.start([&] {
            ++attempts;
            candidate="partial frame";
            if(injectFailure)throw std::runtime_error("injected renderer failure");
            candidate="new complete image";
        });
        while(!worker.ready())std::this_thread::yield();
        try {worker.finish();published=std::move(candidate);recovery.succeeded();}
        catch(const std::exception& error) {recovery.fail(error.what(),now);}
        assert(!worker.busy()); // An exception must leave the future reusable.
    };
    attempt(true,epoch);
    assert(published=="last good image"&&recovery.failed());
    assert(!recovery.dispatchAllowed(epoch+249ms));
    assert(recovery.retryDue(epoch+250ms));
    attempt(false,epoch+250ms);
    assert(published=="new complete image"&&!recovery.failed());
    assert(recovery.error()=="injected renderer failure"); // Explain the recovered failure.
    recovery.dismiss();assert(recovery.error().empty());

    // A permanently broken device/diagnostic must not create a hot retry loop.
    auto now=epoch+1s;
    for(unsigned i=0;i<=Recovery::automaticRetries;++i) {
        attempt(true,now);
        now+=2s;
    }
    assert(recovery.paused());
    assert(!recovery.dispatchAllowed(now+24h));
    recovery.manualRetry();
    assert(recovery.failed()&&!recovery.paused()&&recovery.dispatchAllowed(now));
    attempt(false,now);
    assert(!recovery.failed()&&attempts==7);

    // Actual stalled ordering: a CPU checkpoint completes, then M/N supersedes
    // it before upload. The request must be polled even though an upload waits.
    bool uploadPending=true;
    unsigned long long requestedGeneration=19;
    assert(!viewer::canPollTrainingScene(uploadPending,requestedGeneration));
    requestedGeneration=0; // User requests a different checkpoint at handoff.
    assert(viewer::canPollTrainingScene(uploadPending,requestedGeneration));
    worker.start([&] {requestedGeneration=20;});
    worker.finish();
    assert(!viewer::canPollTrainingScene(uploadPending,requestedGeneration));
    uploadPending=false; // Render the accepted CPU scene before following live again.
    assert(viewer::canPollTrainingScene(uploadPending,requestedGeneration));

    // A long cold compile is observable without being treated as a crash or
    // launching a concurrent worker against the same renderer resources.
    viewer::WorkProgressTimer watchdog;
    using Report = viewer::WorkProgressTimer::Report;
    watchdog.begin(epoch);
    assert(!watchdog.visible(epoch+349ms)&&watchdog.visible(epoch+350ms));
    const auto progress = [&](bool first, bool gpu, auto elapsed) {
        return viewer::previewProgressLabel(watchdog, viewer::renderPreviewActivity,
            "Rendering forward pass", first, gpu, epoch+elapsed);
    };
    assert(progress(true,true,350ms).find("Compiling GPU kernels")!=std::string::npos);
    assert(progress(false,true,350ms).find("Compiling")==std::string::npos);
    assert(watchdog.poll(epoch+1999ms)==Report::None);
    assert(watchdog.poll(epoch+2s)==Report::Started&&watchdog.longRunning());
    assert(watchdog.poll(epoch+6999ms)==Report::None);
    assert(watchdog.poll(epoch+7s)==Report::StillRunning);
    assert(watchdog.poll(epoch+30s)==Report::StillRunning);
    assert(watchdog.poll(epoch+30s)==Report::None); // Delayed frames do not flood the log.
    assert(watchdog.elapsedMilliseconds(epoch+30s)==30000);
    const auto slow = progress(false,true,70s);
    assert(slow.starts_with("70 s") && slow.find("Rendering forward pass")!=std::string::npos);
    assert(slow.find("Compiling GPU kernels can take a few minutes")!=std::string::npos);
    assert(progress(true,false,70s).find("Compiling CPU kernels")!=std::string::npos);
    assert(viewer::previewProgressLabel(watchdog, "Updating training scene", nullptr, true, true, epoch+70s)
        .find("Compiling")==std::string::npos);
    watchdog.finish();assert(!watchdog.visible(epoch+1h)&&!watchdog.longRunning()&&watchdog.poll(epoch+1h)==Report::None);
    watchdog.begin(epoch+1h);assert(!watchdog.longRunning());
    assert(watchdog.poll(epoch+1h+2s)==Report::Started);
    watchdog.finish();
    // A finished renderer is not yet a published frame. Failed presentation
    // retains the old camera, CPU pixels and screenshot as a single unit.
    struct Frame {std::string pixels;int camera;};
    Frame frame{"old pixels",17};
    viewer::PreviewPublication<Frame> publication;
    const auto restore=[&](Frame previous) {frame=std::move(previous);};
    publication.begin(std::move(frame));frame={"new pixels",18};
    publication.finish(false,restore); // Injected GL upload failure, no revision advance.
    assert(frame.pixels=="old pixels"&&frame.camera==17&&!publication.pending());
    publication.begin(std::move(frame));frame={"complete pixels",19};
    publication.finish(true,restore); // GL succeeded; later metadata export may fail.
    assert(frame.pixels=="complete pixels"&&frame.camera==19&&!publication.pending());
    std::cout<<"Preview faults recover with bounded retries and superseded checkpoint loads cannot starve\n";
}
