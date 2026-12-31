// Optional in-process waveform backend. Only Token2Wav and its tensor runtime
// are linked here. The language model and speech decoder run in Rust.
#include "token2wav.h"
#include <memory>
#include <algorithm>
#ifdef _WIN32
#define API extern "C" __declspec(dllexport)
#else
#define API extern "C"
#endif

using namespace omni::flow;
API Token2WavSession * rs_voice_open_v1(const char * root, const char * device) noexcept {
    try {
        std::string dir = std::string(root) + "/";
        auto s = std::make_unique<Token2WavSession>();
        if (!s->init_from_prompt_cache_gguf(dir+"encoder.gguf", dir+"flow_matching.gguf",
            dir+"flow_extra.gguf", dir+"prompt_cache.gguf", dir+"causal_hift.gguf",
            device, device, T2WConfig::deployment_defaults(T2WVersion::O5))) return nullptr;
        return s.release();
    } catch (...) { return nullptr; }
}

API void rs_voice_close_v1(Token2WavSession * s) noexcept { delete s; }

API int rs_voice_push_v1(Token2WavSession * s, const int32_t * tokens, int n,
                         int start, int final, float * out, int capacity) noexcept {
    try {
        if (start && !s->begin_turn()) return -1;
        std::vector<float> pcm;
        if (!s->feed_tokens(tokens, n, final, pcm) || pcm.size() > size_t(capacity)) return -1;
        std::copy(pcm.begin(), pcm.end(), out);
        return int(pcm.size());
    } catch (...) { return -1; }
}
