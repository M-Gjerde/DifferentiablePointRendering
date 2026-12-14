#include "tools/realtime_viewer/LivePacketLease.h"
#include <cassert>
#include <fstream>
#include <future>
#include <iostream>
#include <iterator>

namespace fs=std::filesystem;
int main() {
    const auto root=fs::temp_directory_path()/("pale_packet_lease_"+std::to_string(std::chrono::steady_clock::now().time_since_epoch().count()));
    fs::create_directories(root/"owned");fs::create_directories(root/"other");
    const auto session=root/"owned";
    const auto write=[&](unsigned generation) {
        const auto path=session/("live-"+std::to_string(generation)+".ply");
        std::ofstream(path)<<"immutable packet "<<generation<<'\n';return path;
    };
    auto cache=std::make_unique<viewer::LivePacketLeaseCache>(4);
    const auto original=write(1);
    auto displayed=cache->acquire(original,session);
    const auto leasedPath=displayed->path(),directory=leasedPath.parent_path();
    assert(fs::equivalent(original,leasedPath));
    assert((fs::status(directory).permissions()&(fs::perms::group_all|fs::perms::others_all))==fs::perms::none);
    const auto stamp=fs::last_write_time(leasedPath);
    auto exportReference=cache->retain(leasedPath);assert(exportReference==displayed);
    std::promise<void> continueReader;
    const auto gate=continueReader.get_future().share();
    auto reader=std::async(std::launch::async,[lease=displayed,gate] {
        gate.wait();std::ifstream stream(lease->path());
        return std::string(std::istreambuf_iterator<char>(stream),{});
    });
    // Publish faster than this delayed reader; only three source names survive.
    for(unsigned generation=2;generation<=20;++generation) {
        const auto source=write(generation);auto current=cache->acquire(source,session);
        if(generation>3)fs::remove(session/("live-"+std::to_string(generation-3)+".ply"));
        assert(cache->cachedCount()<=4);
        assert(fs::exists(leasedPath)&&fs::last_write_time(leasedPath)==stamp);
    }
    assert(!fs::exists(original));
    assert(cache->acquire(original,session)==displayed);
    std::size_t files=0;for(const auto& item:fs::directory_iterator(directory))if(item.is_regular_file())++files;
    assert(files==5); // Latest four plus the explicitly displayed/exported packet.
    const auto rejects=[&](const fs::path& source) {
        bool rejected=false;try {(void)cache->acquire(source,session);}catch(const std::exception&) {rejected=true;}assert(rejected);
    };
    std::ofstream(root/"other/live-99.ply")<<"foreign session";rejects(root/"other/live-99.ply");
    fs::create_symlink(root/"other/live-99.ply",session/"live-99.ply");rejects(session/"live-99.ply");
    std::ofstream(session/"gt.ply")<<"not a publication";rejects(session/"gt.ply");
    fs::create_directories(session/"nested");std::ofstream(session/"nested/live-99.ply")<<"nested";rejects(session/"nested/live-99.ply");
    cache.reset();assert(fs::exists(leasedPath));
    continueReader.set_value();assert(reader.get()=="immutable packet 1\n");
    displayed.reset();assert(fs::exists(leasedPath));exportReference.reset();
    assert(!fs::exists(leasedPath)&&!fs::exists(directory));
    fs::remove_all(root);
    std::cout<<"Owned live-packet leases survive delayed reads and publisher cleanup with bounded retention\n";
}
