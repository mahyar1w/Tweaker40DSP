#pragma once

#include "Plugin/PluginProcessor.h"

#include <juce_audio_processors/juce_audio_processors.h>
#include <juce_gui_basics/juce_gui_basics.h>

namespace tweaker40::ui {

class Tweaker40Editor final : public juce::AudioProcessorEditor, private juce::Timer {
public:
    explicit Tweaker40Editor(tweaker40::plugin::Tweaker40AudioProcessor& processorRef)
        : juce::AudioProcessorEditor(processorRef)
        , processor_(processorRef)
        , genericEditor_(processorRef)
    {
        addAndMakeVisible(genericEditor_);
        for (int i = 0; i < processor_.getNumPrograms(); ++i)
            presetBox_.addItem(processor_.getProgramName(i), i + 1);
        presetBox_.setSelectedId(processor_.getCurrentProgram() + 1, juce::dontSendNotification);
        presetBox_.onChange = [this] {
            const int idx = presetBox_.getSelectedId() - 1;
            if (idx >= 0 && idx < processor_.getNumPrograms())
                processor_.setCurrentProgram(idx);
        };
        addAndMakeVisible(presetBox_);
        refreshStatusNow();

        const int width = juce::jmax(560, genericEditor_.getWidth());
        const int height = kHeaderHeight + juce::jmax(340, genericEditor_.getHeight());
        setResizable(true, true);
        setResizeLimits(420, 260, 1200, 1000);
        setSize(width, height);
        startTimerHz(30);
    }

    ~Tweaker40Editor() override
    {
        stopTimer();
    }

    void refreshStatusNow()
    {
        const auto telemetry = processor_.editorTelemetry();

        juce::String nextStatus;
#ifdef TWEAKER40_MATH_PLUGIN
        nextStatus << "Tweaker 40 Math";
#else
        nextStatus << "Engine: " << (processor_.circuitEngineEnabled() ? "Circuit" : "Bypass")
                   << "  |  B+ OT CT: " << juce::String(telemetry.bPlusOtCtVolts, 1) << " V";
#endif
        nextStatus << "  |  CPU: " << juce::String(telemetry.cpuLoadPercent, 1) << "%"
                   << (telemetry.cpuLoadPercent > 100.0 ? " (OVERRUN)" : "")
                   << "  |  Overruns: " << static_cast<juce::int64>(telemetry.overruns);

        if (nextStatus != statusText_)
        {
            statusText_ = nextStatus;
            repaint(0, 0, getWidth(), kHeaderHeight);
        }

        const int activeProgramId = processor_.getCurrentProgram() + 1;
        if (activeProgramId > 0 && presetBox_.getSelectedId() != activeProgramId)
            presetBox_.setSelectedId(activeProgramId, juce::dontSendNotification);
    }

    [[nodiscard]] const juce::String& statusText() const noexcept { return statusText_; }

    void paint(juce::Graphics& g) override
    {
        g.fillAll(juce::Colour(0xff1c1f24));

        const auto header = getLocalBounds().removeFromTop(kHeaderHeight);
        g.setColour(juce::Colour(0xff272b33));
        g.fillRect(header);

        g.setColour(juce::Colour(0xff3c424d));
        g.drawHorizontalLine(header.getBottom() - 1, 0.0f, static_cast<float>(getWidth()));

        auto textBounds = header;
        textBounds.removeFromRight(kPresetBoxWidth + 12);
        g.setColour(juce::Colours::white);
        g.setFont(13.0f);
        g.drawFittedText(statusText_, textBounds.reduced(10, 4), juce::Justification::centredLeft, 1);
    }

    void resized() override
    {
        auto area = getLocalBounds();
        auto header = area.removeFromTop(kHeaderHeight);
        presetBox_.setBounds(header.removeFromRight(kPresetBoxWidth + 8).reduced(4, 4));
        genericEditor_.setBounds(area);
    }

private:
    static constexpr int kHeaderHeight = 32;
    static constexpr int kPresetBoxWidth = 200;

    void timerCallback() override
    {
        refreshStatusNow();
    }

    tweaker40::plugin::Tweaker40AudioProcessor& processor_;
    juce::GenericAudioProcessorEditor genericEditor_;
    juce::ComboBox presetBox_;
    juce::String statusText_;

    JUCE_DECLARE_NON_COPYABLE_WITH_LEAK_DETECTOR(Tweaker40Editor)
};

} // namespace tweaker40::ui
