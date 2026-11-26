#pragma once

#include <cmath>

namespace tweaker40::plugin {

// Keep non-finite host input out of the bypass output.
class DspPassthroughStub {
public:
    static void process(float* const* channels, int numChannels, int numSamples) noexcept
    {
        if (channels == nullptr || numChannels <= 0 || numSamples <= 0)
            return;

        for (int ch = 0; ch < numChannels; ++ch)
        {
            float* channelData = channels[ch];
            if (channelData == nullptr)
                continue;

            for (int i = 0; i < numSamples; ++i)
            {
                if (!std::isfinite(channelData[i]))
                    channelData[i] = 0.0f;
            }
        }
    }
};

} // namespace tweaker40::plugin
