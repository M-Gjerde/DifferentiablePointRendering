#include "tools/realtime_viewer/TrainingLog.h"
#include <cassert>
#include <iostream>

int main() {
    viewer::TrainingLog log;
    log.append("Starting\n\rOptimizing: 1/100");
    log.append("\rOptimizing: 23/100\x1b[K");
    assert(log.text()=="Starting\nOptimizing: 23/100");
    log.append("\r\x1b[2KDone\n\x1b[31");log.append("mTraceback\x1b[0m\r\n");
    assert(log.text()=="Starting\nDone\nTraceback\n");
    log.append("old bar\n\x1b[A\rnew\x1b[K");
    assert(log.text().find("new\n")!=std::string::npos);
    assert(log.text().find("old bar")==std::string::npos);
    log.append("\nUTF-8: ███ 50%\rUTF-8: ██████ 100%\x1b[K");
    assert(log.text().find("██████ 100%")!=std::string::npos);
    viewer::TrainingLog bounded(60);
    for(int i=0;i<100;++i)bounded.append("An older complete log line\n");
    assert(bounded.text().size()<=60);
    bounded.reset();assert(bounded.text().empty());
    std::cout<<"Streaming tqdm carriage-return, split ANSI, cursor-up and bounded log checks passed\n";
}
