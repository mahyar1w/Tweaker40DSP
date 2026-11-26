#pragma once

#include <cstddef>
#include <span>

namespace tweaker40::circuit {

// Sentinel unknown index for ground (node 0) or unbound terminals.
inline constexpr std::size_t kGroundIndex = static_cast<std::size_t>(-1);

// Buffers and device context must outlive each evaluation; callback adds to F and J.
struct NonlinearStamp {
    void* context;
    bool (*evaluate)(void* context,
                     std::span<const double> unknowns,
                     std::span<double> residual,
                     std::span<double> jacobian) noexcept;
};

} // namespace tweaker40::circuit
