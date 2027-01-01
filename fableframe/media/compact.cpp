// SPDX-License-Identifier: Apache-2.0
// Bind the independent OpenH264 and VisualOn libraries. The application owns
// the color transform, access-unit layout, timing and file format.
#include <vo-aacenc/cmnMemory.h>
#include <vo-aacenc/voAAC.h>
#include <wels/codec_api.h>

#include <algorithm>
#include <cstdint>
#include <cstring>
#include <memory>
#include <vector>

namespace {
using Bytes = std::vector<uint8_t>;

uint8_t luma(const uint8_t *p) {
    // Rec. 709 limited range. Coefficients sum to 219/255.
    return uint8_t(16 + ((11966 * p[0] + 40254 * p[1] + 4064 * p[2] + 32768) >> 16));
}

struct Encoder {
    ISVCEncoder *video = nullptr;
    SSourcePicture frame{};
    Bytes yuv, packet;
    int fps = 0, index = 0;
    bool started = false;
    ~Encoder() {
        if (video) {
            if (started)
                video->Uninitialize();
            WelsDestroySVCEncoder(video);
        }
    }

    bool begin(int width, int height, int rate, int qp) {
        if (width < 16 || height < 16 || (width | height) & 1 || width > 8192 || height > 8192 ||
            rate < 1 || rate > 240 || qp < 1 || qp > 51)
            return false;
        if (WelsCreateSVCEncoder(&video) || !video)
            return false;
        int logging = WELS_LOG_ERROR;
        video->SetOption(ENCODER_OPTION_TRACE_LEVEL, &logging);
        SEncParamExt params{};
        if (video->GetDefaultParams(&params))
            return false;
        fps = rate;
        params.iUsageType = CAMERA_VIDEO_REAL_TIME;
        params.iPicWidth = width;
        params.iPicHeight = height;
        params.iTargetBitrate = std::clamp(width * height * 4, 160000, 32000000);
        params.iRCMode = RC_OFF_MODE;
        params.fMaxFrameRate = float(std::min(rate, 60));
        params.iTemporalLayerNum = 1;
        params.iSpatialLayerNum = 1;
        params.iComplexityMode = HIGH_COMPLEXITY;
        params.uiIntraPeriod = 2 * rate;
        params.iNumRefFrame = 3;
        params.iEntropyCodingModeFlag = 1;
        params.eSpsPpsIdStrategy = CONSTANT_ID;
        params.bEnableFrameSkip = false;
        params.bEnableDenoise = false;
        params.bEnableBackgroundDetection = false;
        params.bEnableAdaptiveQuant = false;
        params.bEnableSceneChangeDetect = false;
        params.iMultipleThreadIdc = 1;
        params.iMaxQp = 51;
        params.iMinQp = 1;
        auto &layer = params.sSpatialLayers[0];
        layer.iVideoWidth = width;
        layer.iVideoHeight = height;
        layer.fFrameRate = params.fMaxFrameRate;
        layer.iSpatialBitrate = params.iTargetBitrate;
        layer.iDLayerQp = qp;
        layer.uiProfileIdc = PRO_HIGH;
        layer.sSliceArgument.uiSliceMode = SM_SINGLE_SLICE;
        layer.bVideoSignalTypePresent = true;
        layer.uiVideoFormat = 5;
        layer.bFullRange = false;
        layer.bColorDescriptionPresent = true;
        layer.uiColorPrimaries = layer.uiTransferCharacteristics = layer.uiColorMatrix = 1;
        if (video->InitializeExt(&params))
            return false;
        started = true;
        yuv.resize(size_t(width) * height * 3 / 2);
        frame.iColorFormat = videoFormatI420;
        frame.iPicWidth = width;
        frame.iPicHeight = height;
        frame.iStride[0] = width;
        frame.iStride[1] = frame.iStride[2] = width / 2;
        frame.pData[0] = yuv.data();
        frame.pData[1] = yuv.data() + width * height;
        frame.pData[2] = frame.pData[1] + width * height / 4;
        return true;
    }

    void convert(const uint8_t *rgb) {
        const int w = frame.iPicWidth, h = frame.iPicHeight;
        for (int y = 0; y < h; y += 2)
            for (int x = 0; x < w; x += 2) {
                int k = y * w + x;
                const uint8_t *a = rgb + 3 * k, *b = a + 3 * w;
                frame.pData[0][k] = luma(a);
                frame.pData[0][k + 1] = luma(a + 3);
                frame.pData[0][k + w] = luma(b);
                frame.pData[0][k + w + 1] = luma(b + 3);
                auto sum = [&](int i) { return a[i] + a[i + 3] + b[i] + b[i + 3]; };
                int r = sum(0), g = sum(1), blue = sum(2), j = (y / 2) * (w / 2) + x / 2;
                auto quant = [](int v) { return uint8_t((v + (128 << 18) + (1 << 17)) >> 18); };
                frame.pData[1][j] = quant(-6596 * r - 22188 * g + 28784 * blue);
                frame.pData[2][j] = quant(28784 * r - 26145 * g - 2639 * blue);
            }
        frame.uiTimeStamp = (int64_t(index++) * 1000 + fps / 2) / fps;
    }

    bool encode(const uint8_t *rgb) {
        convert(rgb);
        SFrameBSInfo bs{};
        if (video->EncodeFrame(&frame, &bs) || bs.eFrameType == videoFrameTypeSkip)
            return false;
        packet.clear();
        // An MP4 sample uses big-endian lengths instead of Annex B start codes.
        for (int i = 0; i < bs.iLayerNum; ++i) {
            auto &layer = bs.sLayerInfo[i];
            const uint8_t *p = layer.pBsBuf;
            for (int j = 0; j < layer.iNalCount; ++j) {
                int n = layer.pNalLengthInByte[j];
                if (n < 4 || p[0] || p[1])
                    return false;
                int start = (p[2] == 1 ? 3 : 4);
                if (n <= start || p[start - 1] != 1)
                    return false;
                for (int k = 3; k >= 0; --k)
                    packet.push_back(uint8_t((n - start) >> (8 * k)));
                packet.insert(packet.end(), p + start, p + n);
                p += n;
            }
        }
        return !packet.empty();
    }
};

struct Sound {
    VO_HANDLE handle = nullptr;
    VO_AUDIO_CODECAPI api{};
    VO_MEM_OPERATOR memory{};
    VO_CODEC_INIT_USERDATA init{};
    ~Sound() {
        if (handle)
            api.Uninit(handle);
    }

    bool begin() {
        if (voGetAACEncAPI(&api))
            return false;
        memory = {cmnMemAlloc, cmnMemFree,    cmnMemSet, cmnMemCopy,
                  cmnMemCheck, cmnMemCompare, cmnMemMove};
        init.memflag = VO_IMF_USERMEMOPERATOR;
        init.memData = &memory;
        if (api.Init(&handle, VO_AUDIO_CodingAAC, &init) != VO_ERR_NONE)
            return false;
        AACENC_PARAM options{48000, 192000, 2, 0};
        return api.SetParam(handle, VO_PID_AAC_ENCPARAM, &options) == VO_ERR_NONE;
    }
};
} // namespace

extern "C" Encoder *open_video(int w, int h, int fps, int qp) {
    try {
        auto codec = std::make_unique<Encoder>();
        return codec->begin(w, h, fps, qp) ? codec.release() : nullptr;
    } catch (...) {
        return nullptr;
    }
}

extern "C" const uint8_t *encode_video(Encoder *ctx, const uint8_t *rgb, size_t *size) {
    try {
        if (!ctx || !rgb || !size || !ctx->encode(rgb))
            return nullptr;
        *size = ctx->packet.size();
        return ctx->packet.data();
    } catch (...) {
        return nullptr;
    }
}

extern "C" void close_video(Encoder *ctx) {
    delete ctx;
}

extern "C" Sound *open_audio() {
    try {
        auto codec = std::make_unique<Sound>();
        return codec->begin() ? codec.release() : nullptr;
    } catch (...) {
        return nullptr;
    }
}

extern "C" int encode_audio(Sound *ctx, uint8_t *pcm, uint8_t *out) {
    if (!ctx || !pcm || !out)
        return -1;
    VO_CODECBUFFER src{pcm, 4096, 0}, dst{out, 8192, 0};
    VO_AUDIO_OUTPUTINFO info{};
    if (ctx->api.SetInputData(ctx->handle, &src) != VO_ERR_NONE)
        return -1;
    if (ctx->api.GetOutputData(ctx->handle, &dst, &info) != VO_ERR_NONE)
        return -1;
    return int(dst.Length);
}

extern "C" void close_audio(Sound *ctx) {
    delete ctx;
}
