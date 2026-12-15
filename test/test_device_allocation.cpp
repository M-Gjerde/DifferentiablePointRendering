#include "Pale/Core/DeviceAllocation.h"

#include <cassert>
#include <iostream>
#include <set>
#include <stdexcept>

int main() {
    // Failure of any one sensor buffer must release every earlier allocation,
    // whether the allocator reports failure by null or by exception.
    constexpr int sensorBuffers = 13;
    for(bool throws:{false,true})for(int failure=0;failure<sensorBuffers;++failure) {
        std::set<void*> live;
        const auto release=[&](void* pointer) {
            assert(live.erase(pointer)==1);
            delete[] static_cast<int*>(pointer);
        };
        bool failed=false;
        try {
            Pale::detail::AllocationBatch<sensorBuffers,decltype(release)> transaction(release);
            for(int i=0;i<sensorBuffers;++i) {
                int* pointer=nullptr;
                if(i==failure&&throws)throw std::bad_alloc();
                if(i!=failure) {pointer=new int[4];live.insert(pointer);}
                transaction.add(pointer);
            }
            transaction.commit();
        } catch(const std::bad_alloc&) {failed=true;}
        assert(failed&&live.empty());
    }

    std::set<void*> live;
    int* current=new int[2]{17,29};live.insert(current);
    int* original=current;
    unsigned count=2;
    const auto release=[&](void* pointer) {
        assert(live.erase(pointer)==1);delete[] static_cast<int*>(pointer);
    };
    for(bool throws:{false,true}) {
        bool failed=false;
        try {
            Pale::detail::replaceDeviceAllocation(current,8,
                [&](std::size_t)->int* {if(throws)throw std::bad_alloc();return nullptr;},release);
            count=8;
        }catch(const std::bad_alloc&) {failed=true;}
        assert(failed&&current==original&&count==2&&current[0]==17&&current[1]==29&&live.size()==1);
    }
    // A retry after either failure really allocates the requested storage and
    // releases the original exactly once; zero-size replacement also cleans up.
    Pale::detail::replaceDeviceAllocation(current,8,[&](std::size_t size) {
        auto* next=new int[size]{};live.insert(next);return next;
    },release);
    count=8;assert(current!=original&&count==8&&live.size()==1);
    Pale::detail::replaceDeviceAllocation(current,0,[](std::size_t)->int* {assert(false);return nullptr;},release);
    assert(!current&&live.empty());
    std::cout<<"Device allocation failure preserves old storage and frees all partial sensor buffers\n";
}
