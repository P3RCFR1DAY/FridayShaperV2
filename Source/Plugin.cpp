#include <juce_audio_utils/juce_audio_utils.h>
using namespace juce;
using APVTS = AudioProcessorValueTreeState;
struct Knob { const char* id; const char* name; float lo, hi, def; };
static const Knob knobs[] = { {"vpitch","Voice Pitch",-12,12,0}, {"layer","Dry Layer",0,1,0},
    {"drive","Drive",0,1,0}, {"amount","Shape Amount",0,1,1}, {"mix","Mix",0,1,1},
    {"smooth","Smooth",0,1,0.3f}, {"width","Width",0,2,1}, {"reverb","Reverb",0,1,0}, {"output","Output dB",-18,12,0} };
static const StringArray loops {"1/2 beat","1 beat","2 beats","1 bar","2 bars"}, dirt {"Tape","Tube","Hard Clip","Foldback","Bitcrush"};
static const float loopBeats[] = {0.5f, 1, 2, 4, 8};
static APVTS::ParameterLayout layout() {
    APVTS::ParameterLayout l;
    for (auto& k : knobs) l.add(std::make_unique<AudioParameterFloat>(ParameterID{k.id,1}, k.name, k.lo, k.hi, k.def));
    l.add(std::make_unique<AudioParameterChoice>(ParameterID{"loop",1}, "Loop", loops, 1));
    l.add(std::make_unique<AudioParameterChoice>(ParameterID{"type",1}, "Dirt", dirt, 0));
    return l;
}
static constexpr int LANES = 5, PTS = 64;
static const float flat[LANES] = {1, 1, 0.5f, 0.5f, 0};

struct Shifter {
    std::vector<float> buf; int w = 0; float d = 0, len = 1;
    void prepare(double sr) { buf.assign((size_t)(sr * 0.1), 0.f); len = (float)(sr * 0.035); w = 0; d = 0; }
    float read(float back) const {
        int n = (int)buf.size(); float p = (float)w - back - 1.f; while (p < 0) p += (float)n;
        int i = (int)p; float f = p - (float)i;
        return buf[(size_t)(i % n)] * (1 - f) + buf[(size_t)((i + 1) % n)] * f;
    }
    float process(float x, float ratio) {
        buf[(size_t)w] = x;
        d += 1.f - ratio; while (d >= len) d -= len; while (d < 0) d += len;
        float g = std::sin(MathConstants<float>::pi * d / len); g *= g;
        float y = read(d) * g + read(std::fmod(d + len * 0.5f, len)) * (1 - g);
        w = (w + 1) % (int)buf.size(); return y;
    }
};

class FridayShaper : public AudioProcessor {
    AudioBuffer<float> ring; int w = 0; Reverb verb; double sr = 44100, freeBeat = 0; Shifter sh[2]; float lp[2] = {}, sm[LANES] = {};
public:
    APVTS state{*this, nullptr, "state", layout()};
    std::atomic<float> curve[LANES][PTS]; std::atomic<float> head{0};
    float get(const char* id) const { return state.getRawParameterValue(id)->load(); }
    FridayShaper() : AudioProcessor(BusesProperties().withInput("In", AudioChannelSet::stereo()).withOutput("Out", AudioChannelSet::stereo())) {
        for (int l = 0; l < LANES; ++l) for (auto& p : curve[l]) p = flat[l];
    }
    bool isBusesLayoutSupported(const BusesLayout& l) const override {
        return l.getMainInputChannelSet() == AudioChannelSet::stereo() && l.getMainOutputChannelSet() == AudioChannelSet::stereo();
    }
    void prepareToPlay(double s, int) override {
        sr = s; verb.setSampleRate(s); verb.reset(); ring.setSize(2, (int)(s * 16)); ring.clear(); w = 0; sh[0].prepare(s); sh[1].prepare(s);
        for (int l = 0; l < LANES; ++l) sm[l] = flat[l];
    }
    void releaseResources() override {}
    void processBlock(AudioBuffer<float>& b, MidiBuffer&) override {
        ScopedNoDenormals nd;
        double bpm = 140, ppq = freeBeat; bool playing = false;
        if (auto* ph = getPlayHead()) if (auto pos = ph->getPosition()) {
            if (auto x = pos->getBpm()) bpm = jmax(40.0, *x);
            playing = pos->getIsPlaying();
            if (playing) if (auto x = pos->getPpqPosition()) ppq = *x;
        }
        double step = bpm / 60.0 / sr, span = loopBeats[(int)get("loop")];
        float vp = get("vpitch"), layer = get("layer"), drive = get("drive"), amt = get("amount"), mix = get("mix");
        int type = (int)get("type"), size = ring.getNumSamples();
        float glide = 0.05f * std::pow(0.01f, get("smooth")), width = get("width"), room = get("reverb");
        for (int i = 0; i < b.getNumSamples(); ++i) {
            double ph = std::fmod(jmax(0.0, ppq + i * step), span) / span;
            double at = ph * PTS; int a = (int)at % PTS, c = (a + 1) % PTS; float f = (float)(at - std::floor(at));
            for (int l = 0; l < LANES; ++l) {
                float t = curve[l][a] * (1 - f) + curve[l][c] * f;
                sm[l] += ((flat[l] + (t - flat[l]) * amt) - sm[l]) * glide;
            }
            float semis = vp + (sm[2] - 0.5f) * 24.f;
            double back = jmin((double)size - 2, sm[4] * span * 60.0 / bpm * sr);
            float cut = 80.f * std::pow(250.f, sm[1]);
            float co = 1.f - std::exp(-MathConstants<float>::twoPi * jmin(cut, (float)sr * 0.45f) / (float)sr);
            for (int ch = 0; ch < 2; ++ch) {
                float in = b.getSample(ch, i); ring.setSample(ch, w, in);
                double p = w - back; if (p < 0) p += size;
                int r = (int)p; float rf = (float)(p - r);
                float v = ring.getSample(ch, r % size) * (1 - rf) + ring.getSample(ch, (r + 1) % size) * rf;
                float moved = sh[ch].process(v, std::pow(2.f, semis / 12.f));
                if (std::abs(semis) > 0.05f) v = moved + v * layer;
                if (drive > 0) {
                    float x = v * (1 + drive * 14), y;
                    if (type == 0) y = std::tanh(x);
                    else if (type == 1) y = std::tanh(x + 0.35f) - std::tanh(0.35f);
                    else if (type == 2) y = jlimit(-0.8f, 0.8f, x);
                    else if (type == 3) y = std::sin(x * 1.5f);
                    else { float q = std::pow(2.f, 10.f - 8.f * drive); y = std::round(v * q) / q; }
                    v += (y * (1 - drive * 0.35f) - v) * jmin(1.f, drive * 3);
                }
                lp[ch] += co * (v - lp[ch]); if (sm[1] < 0.995f) v = lp[ch];
                float pan = ch == 0 ? jmin(1.f, 2 - 2 * sm[3]) : jmin(1.f, 2 * sm[3]);
                v *= sm[0] * pan;
                b.setSample(ch, i, in + (v - in) * mix);
            }
            w = (w + 1) % size; head = (float)ph;
        }
        auto* L = b.getWritePointer(0); auto* R = b.getWritePointer(1);
        for (int i = 0; i < b.getNumSamples(); ++i) {
            float m = 0.5f * (L[i] + R[i]), side = 0.5f * (L[i] - R[i]) * width;
            L[i] = m + side; R[i] = m - side;
        }
        Reverb::Parameters rp; rp.roomSize = 0.75f; rp.wetLevel = room * 0.4f; rp.dryLevel = 0.5f; verb.setParameters(rp);
        verb.processStereo(L, R, b.getNumSamples());
        b.applyGain(Decibels::decibelsToGain(get("output")));
        freeBeat = ppq + b.getNumSamples() * step;
    }
    AudioProcessorEditor* createEditor() override;
    bool hasEditor() const override { return true; }
    const String getName() const override { return "FridayShaper V2"; }
    bool acceptsMidi() const override { return false; }
    bool producesMidi() const override { return false; }
    double getTailLengthSeconds() const override { return 0; }
    int getNumPrograms() override { return 1; }
    int getCurrentProgram() override { return 0; }
    void setCurrentProgram(int) override {}
    const String getProgramName(int) override { return {}; }
    void changeProgramName(int, const String&) override {}
    void getStateInformation(MemoryBlock& d) override {
        auto tree = state.copyState();
        for (int l = 0; l < LANES; ++l) { StringArray v; for (auto& p : curve[l]) v.add(String(p.load(), 3)); tree.setProperty("lane" + String(l), v.joinIntoString(","), nullptr); }
        if (auto x = tree.createXml()) copyXmlToBinary(*x, d);
    }
    void setStateInformation(const void* d, int s) override {
        if (auto x = getXmlFromBinary(d, s)) {
            auto tree = ValueTree::fromXml(*x);
            for (int l = 0; l < LANES; ++l) {
                auto v = StringArray::fromTokens(tree.getProperty("lane" + String(l)).toString(), ",", "");
                if (v.size() == PTS) for (int i = 0; i < PTS; ++i) curve[l][i] = v[i].getFloatValue();
            }
            state.replaceState(tree);
        }
    }
};

static const Colour ink(0xff000000), card(0xff0e0e11), line(0xff26262c), text(0xfff5f5f7), dim(0xff86868b), accent(0xff2f9bff);
static Font ui(float h, bool bold = false) { return Font(FontOptions("Segoe UI", h, bold ? Font::bold : Font::plain)); }

struct Noir : LookAndFeel_V4 {
    Noir() {
        setDefaultSansSerifTypefaceName("Segoe UI");
        setColour(Slider::textBoxTextColourId, dim); setColour(Slider::textBoxOutlineColourId, Colours::transparentBlack);
        setColour(ComboBox::textColourId, text); setColour(PopupMenu::backgroundColourId, card);
        setColour(PopupMenu::textColourId, text); setColour(PopupMenu::highlightedBackgroundColourId, accent);
    }
    void drawRotarySlider(Graphics& g, int x, int y, int w, int h, float pos, float a0, float a1, Slider&) override {
        auto c = Rectangle<int>(x, y, w, h).toFloat().getCentre();
        float r = (float)jmin(w, h) * 0.5f - 3, a = a0 + pos * (a1 - a0);
        Path t, v; t.addCentredArc(c.x, c.y, r, r, 0, a0, a1, true); v.addCentredArc(c.x, c.y, r, r, 0, a0, a, true);
        PathStrokeType stroke(2.5f, PathStrokeType::curved, PathStrokeType::rounded);
        g.setColour(line); g.strokePath(t, stroke); g.setColour(accent); g.strokePath(v, stroke);
        float b = r - 6;
        g.setGradientFill(ColourGradient(Colour(0xff2c2c32), c.x, c.y - b, Colour(0xff09090b), c.x, c.y + b, false));
        g.fillEllipse(c.x - b, c.y - b, b * 2, b * 2);
        g.setColour(Colours::white.withAlpha(0.08f)); g.drawEllipse(c.x - b, c.y - b, b * 2, b * 2, 1);
        g.setColour(text); g.drawLine({c.getPointOnCircumference(b * 0.5f, a), c.getPointOnCircumference(b - 3, a)}, 2);
    }
    void drawButtonBackground(Graphics& g, Button& b, const Colour&, bool over, bool down) override {
        auto r = b.getLocalBounds().toFloat().reduced(1);
        g.setColour(b.getToggleState() ? text : down ? line : over ? Colour(0xff1c1c21) : card);
        g.fillRoundedRectangle(r, r.getHeight() / 2);
    }
    void drawButtonText(Graphics& g, TextButton& b, bool, bool) override {
        g.setColour(b.getToggleState() ? ink : text); g.setFont(ui(13.f)); g.drawText(b.getButtonText(), b.getLocalBounds(), Justification::centred);
    }
    void drawComboBox(Graphics& g, int w, int h, bool, int, int, int, int, ComboBox&) override {
        g.setColour(card); g.fillRoundedRectangle(0, 0, (float)w, (float)h, 9);
        Path p; p.startNewSubPath((float)w - 19, (float)h * 0.44f); p.lineTo((float)w - 15, (float)h * 0.58f); p.lineTo((float)w - 11, (float)h * 0.44f);
        g.setColour(dim); g.strokePath(p, PathStrokeType(1.5f));
    }
};

// lane shapes: 0 flat, then named curves
static float shapeAt(int id, int lane, float x) {
    auto frac = [](float v) { return v - std::floor(v); };
    const float tau = MathConstants<float>::twoPi;
    switch (id) {
        case 1: return jmin(1.f, frac(x * 4) * 1.8f);          // pump
        case 2: return frac(x * 4) < 0.5f ? 1.f : 0.f;          // gate
        case 3: return frac(x * 8) < 0.5f ? 1.f : 0.f;          // fast gate
        case 4: return x * 0.5f;                                // half time
        case 5: return x < 0.75f ? 0.f : (x - 0.75f) * (x - 0.75f) * 2; // tape dip
        case 6: return x < 0.5f ? 0.5f : 1.f - x;               // dive
        case 7: return 0.5f + 0.5f * std::sin(x * tau);         // sine
        case 8: return 0.15f + 0.85f * x;                       // rise
        case 9: return 1.f - 0.85f * x;                         // fall
        case 10: return x < 0.5f ? 0.5f : 1.f;                  // octave up second half
        case 11: return 0.5f + std::floor(x * 4) / 8.f;         // pitch stairs
        case 12: return frac(x * 4) * 0.25f;                    // stutter time
        case 13: return std::fmod(std::floor(x * 8) * 5, 8.f) / 7.f; // random steps
        default: return flat[lane];
    }
}
struct Preset { const char* name; int vol, filt, pitch, pan, time; float vp, layer, drive; int type, loop; };
static const Preset presets[] = {
 {"Init",0,0,0,0,0,0,0,0,0,1}, {"Sidechain Pump",1,0,0,0,0,0,0,0,0,1}, {"Deep Pump",1,1,0,0,0,0,0,0.15f,0,2},
 {"Trance Gate",2,0,0,0,0,0,0,0,0,2}, {"Hyper Gate",3,0,0,0,0,0,0,0,0,2}, {"Half Time",0,0,0,0,4,0,0,0,0,2},
 {"Half Time Murk",0,9,0,0,4,0,0,0.2f,1,3}, {"Tape Dip",0,0,0,0,5,0,0,0,0,3}, {"Pitch Dive",0,0,6,0,0,0,0,0,0,3},
 {"Octave Flip",0,0,10,0,0,0,0,0,0,3}, {"Pitch Stairs",0,0,11,0,0,0,0,0,0,3}, {"Siren",0,0,7,0,0,0,0,0.2f,1,2},
 {"Auto Pan",0,0,0,7,0,0,0,0,0,1}, {"Wide Chop",2,0,0,13,0,0,0,0,0,3}, {"Filter Rise",0,8,0,0,0,0,0,0,0,4},
 {"Filter Fall",0,9,0,0,0,0,0,0,0,4}, {"Wobble",0,7,0,0,0,0,0,0.3f,0,1}, {"Beat Repeat",0,0,0,0,12,0,0,0,0,3},
 {"Glitch Grid",3,13,13,13,0,0,0,0.3f,4,3}, {"Scratchy",0,0,0,0,7,0,0,0,0,0}, {"High Voice",0,0,0,0,0,4,0.2f,0.15f,0,1},
 {"Deep Voice",0,0,0,0,0,-4,0.3f,0.2f,1,1}, {"Demon",0,0,0,0,0,-12,0.4f,0.45f,1,1}, {"Helium",0,0,0,0,0,7,0,0,0,1},
 {"Blown Out",0,0,0,0,0,0,0,0.85f,2,1}, {"Warm Tape",0,0,0,0,0,0,0,0.3f,0,1}, {"Broken Radio",0,0,0,0,0,0,0,0.7f,4,1},
 {"Alien",0,7,7,0,0,7,0.2f,0.5f,3,2}, {"Underwater",0,9,0,7,0,-2,0,0,0,3}, {"Drop Builder",3,8,8,0,0,0,0,0.3f,0,4} };

class Editor : public AudioProcessorEditor, private Timer {
    FridayShaper& proc; Noir look; int lane = 0, last = -1;
    OwnedArray<Slider> sliders; OwnedArray<Label> labels; OwnedArray<APVTS::SliderAttachment> sa;
    OwnedArray<TextButton> tabs, tools; TextButton prev{"<"}, next{">"}; ComboBox preset, loop, type;
    std::unique_ptr<APVTS::ComboBoxAttachment> la, ta;
    const Rectangle<float> pad{24, 116, 852, 262};
    void set(const char* id, float v) { auto* p = proc.state.getParameter(id); p->setValueNotifyingHost(p->convertTo0to1(v)); }
    void load(int n) {
        const auto& p = presets[n]; const int ids[] = {p.vol, p.filt, p.pitch, p.pan, p.time};
        for (int l = 0; l < LANES; ++l) for (int i = 0; i < PTS; ++i) proc.curve[l][i] = shapeAt(ids[l], l, (float)i / PTS);
        for (auto& k : knobs) set(k.id, k.def);
        set("vpitch", p.vp); set("layer", p.layer); set("drive", p.drive); set("type", (float)p.type); set("loop", (float)p.loop);
    }
    void tool(int t) {
        float v[PTS]; for (int i = 0; i < PTS; ++i) v[i] = proc.curve[lane][i];
        Random r;
        for (int i = 0; i < PTS; ++i) {
            float o = v[i];
            if (t == 0) o = 1 - v[i];
            if (t == 1) o = v[(i + PTS - 4) % PTS];
            if (t == 2) o = (v[(i + PTS - 1) % PTS] + v[i] * 2 + v[(i + 1) % PTS]) / 4;
            if (t == 3) { static float held = 0; if (i % 4 == 0) held = r.nextFloat(); o = held; }
            if (t == 4) o = flat[lane];
            proc.curve[lane][i] = o;
        }
        repaint();
    }
    void draw(Point<float> pt) {
        int i = jlimit(0, PTS - 1, (int)((pt.x - pad.getX()) / pad.getWidth() * PTS));
        float v = jlimit(0.f, 1.f, (pad.getBottom() - pt.y) / pad.getHeight());
        int s = last < 0 ? i : last; float from = proc.curve[lane][s];
        for (int k = jmin(s, i); k <= jmax(s, i); ++k)
            proc.curve[lane][k] = i == s ? v : from + (v - from) * (float)(k - s) / (float)(i - s);
        last = i; repaint();
    }
    Path lanePath(int l) const {
        Path p;
        for (int i = 0; i <= PTS; ++i) {
            float x = pad.getX() + pad.getWidth() * (float)i / PTS, y = pad.getBottom() - 6 - (pad.getHeight() - 12) * proc.curve[l][i % PTS].load();
            if (i == 0) p.startNewSubPath(x, y); else p.lineTo(x, y);
        }
        return p;
    }
    void timerCallback() override { repaint(pad.toNearestInt()); }
public:
    Editor(FridayShaper& p) : AudioProcessorEditor(p), proc(p) {
        setLookAndFeel(&look);
        for (auto& k : knobs) {
            auto* sl = sliders.add(new Slider(Slider::RotaryHorizontalVerticalDrag, Slider::TextBoxBelow));
            auto* lb = labels.add(new Label({}, k.name)); lb->setJustificationType(Justification::centred);
            lb->setColour(Label::textColourId, text); lb->setFont(ui(12.f)); addAndMakeVisible(sl); addAndMakeVisible(lb);
            sa.add(new APVTS::SliderAttachment(p.state, k.id, *sl)); sl->setNumDecimalPlacesToDisplay(2); sl->updateText();
        }
        static const char* lanes[] = {"Volume","Filter","Pitch","Pan","Time"};
        for (int i = 0; i < LANES; ++i) {
            auto* b = tabs.add(new TextButton(lanes[i])); b->setRadioGroupId(1); b->setClickingTogglesState(true);
            b->onClick = [this, i] { lane = i; repaint(); }; addAndMakeVisible(b);
        }
        tabs[0]->setToggleState(true, dontSendNotification);
        static const char* names[] = {"Invert","Shift","Smooth","Random","Reset"};
        for (int i = 0; i < 5; ++i) { auto* b = tools.add(new TextButton(names[i])); b->onClick = [this, i] { tool(i); }; addAndMakeVisible(b); }
        int n = 1; for (auto& pr : presets) preset.addItem(pr.name, n++);
        preset.setTextWhenNothingSelected("Presets");
        preset.onChange = [this] { if (preset.getSelectedItemIndex() >= 0) load(preset.getSelectedItemIndex()); };
        auto step = [this](int d) { int c = preset.getNumItems(); preset.setSelectedItemIndex((jmax(0, preset.getSelectedItemIndex()) + d + c) % c); };
        prev.onClick = [step] { step(-1); }; next.onClick = [step] { step(1); };
        loop.addItemList(loops, 1); type.addItemList(dirt, 1);
        la = std::make_unique<APVTS::ComboBoxAttachment>(p.state, "loop", loop);
        ta = std::make_unique<APVTS::ComboBoxAttachment>(p.state, "type", type);
        for (auto* c : std::initializer_list<Component*>{&preset,&prev,&next,&loop,&type}) addAndMakeVisible(c);
        setSize(900, 600); startTimerHz(60);
    }
    ~Editor() override { stopTimer(); setLookAndFeel(nullptr); }
    void mouseDown(const MouseEvent& e) override { last = -1; if (pad.contains(e.position)) draw(e.position); }
    void mouseDrag(const MouseEvent& e) override { if (pad.contains(e.mouseDownPosition)) draw(e.position); }
    void paint(Graphics& g) override {
        g.fillAll(ink);
        g.setColour(text); g.setFont(ui(26.f, true)); g.drawText("V2", 26, 16, 50, 32, Justification::left);
        g.setColour(dim); g.setFont(ui(13.f)); g.drawText("FridayShaper  by percfriday", 72, 22, 260, 22, Justification::left);
        g.setColour(card); g.fillRoundedRectangle(pad, 16); g.fillRoundedRectangle(24, 440, 852, 142, 16);
        g.setColour(line.withAlpha(0.7f));
        for (int i = 1; i < 16; ++i) g.drawVerticalLine((int)(pad.getX() + pad.getWidth() * (float)i / 16), pad.getY() + (i % 4 ? 8.f : 0.f), pad.getBottom() - (i % 4 ? 8.f : 0.f));
        for (int l = 0; l < LANES; ++l) if (l != lane) { g.setColour(Colours::white.withAlpha(0.07f)); g.strokePath(lanePath(l), PathStrokeType(1)); }
        auto path = lanePath(lane);
        Path fill(path); fill.lineTo(pad.getRight(), pad.getBottom()); fill.lineTo(pad.getX(), pad.getBottom()); fill.closeSubPath();
        g.setGradientFill(ColourGradient(accent.withAlpha(0.28f), 0, pad.getY(), accent.withAlpha(0.f), 0, pad.getBottom(), false)); g.fillPath(fill);
        g.setColour(accent); g.strokePath(path, PathStrokeType(2.2f, PathStrokeType::curved));
        float h = proc.head.load(), hx = pad.getX() + pad.getWidth() * h;
        float hy = pad.getBottom() - 6 - (pad.getHeight() - 12) * proc.curve[lane][(int)(h * PTS) % PTS].load();
        g.setColour(Colours::white.withAlpha(0.35f)); g.drawVerticalLine((int)hx, pad.getY(), pad.getBottom());
        g.setColour(text); g.fillEllipse(hx - 4, hy - 4, 8, 8);
    }
    void resized() override {
        prev.setBounds(590, 18, 30, 30); preset.setBounds(626, 18, 214, 30); next.setBounds(846, 18, 30, 30);
        for (int i = 0; i < LANES; ++i) tabs[i]->setBounds(24 + i * 100, 70, 96, 32);
        for (int i = 0; i < 5; ++i) tools[i]->setBounds(24 + i * 92, 394, 88, 30);
        loop.setBounds(618, 394, 124, 30); type.setBounds(752, 394, 124, 30);
        for (int i = 0; i < sliders.size(); ++i) {
            int x = 27 + i * 94; labels[i]->setBounds(x, 452, 94, 18); sliders[i]->setBounds(x + 8, 476, 78, 96);
        }
    }
};

AudioProcessorEditor* FridayShaper::createEditor() { return new Editor(*this); }
AudioProcessor* JUCE_CALLTYPE createPluginFilter() { return new FridayShaper(); }
