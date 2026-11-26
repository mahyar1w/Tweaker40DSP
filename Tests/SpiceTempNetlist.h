#pragma once

#include <cstdio>
#include <cstdlib>
#include <stdexcept>
#include <unistd.h>

class SpiceTempNetlist {
public:
    SpiceTempNetlist()
    {
        const int fd = ::mkstemp(path_);
        if (fd < 0)
            throw std::runtime_error("Could not create temporary ngspice netlist");
        ::close(fd);
    }

    ~SpiceTempNetlist() { std::remove(path_); }
    SpiceTempNetlist(const SpiceTempNetlist&) = delete;
    SpiceTempNetlist& operator=(const SpiceTempNetlist&) = delete;

    const char* path() const noexcept { return path_; }

private:
    char path_[sizeof("/tmp/tweaker40-spice-XXXXXX")] = "/tmp/tweaker40-spice-XXXXXX";
};
