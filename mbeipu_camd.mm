// SPDX-License-Identifier: MIT
// mbeipu_camd.mm — Root daemon for Huawei MateBook E 2023 Intel IPU6EP Camera Stack (Phase 3).
//  - Connects to MbeIpu6Cam.kext (v0.4.0) via IOUserClient & zero-copy IOConnectMapMemory
//  - Authenticates ipu6epadln_fw.bin once on startup
//  - Runs real-time Metal 2 Compute Shader SoftISP (Malvar-He-Cutler 5x5 Debayer + BLC +
//    neutral-weighted AWB + per-sensor 3x3 CCM + sRGB + BT.709 NV12 720p/1080p) with CPU fallback
//  - Runs closed-loop AE/AGC with provisional per-sensor profiles, updating sensor exposure & gain live over I2C
//  - Runs rear GC8034 contrast AF (DW9714) one-shot sweep, with manual VCM override
//  - Serves NV12 frames over /var/run/mbeipu_camd.sock to CMIOExtension & MbeIpu6Camera.app
//  - Automatically powers down sensor, privacy LED & ISYS when no clients are streaming!

#import <CoreFoundation/CoreFoundation.h>
#import <Foundation/Foundation.h>
#import <IOKit/IOKitLib.h>
#import <Metal/Metal.h>

#include <arpa/inet.h>
#include <errno.h>
#include <fcntl.h>
#include <mach/mach_time.h>
#include <math.h>
#include <poll.h>
#include <pthread.h>
#include <signal.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/socket.h>
#include <sys/stat.h>
#include <sys/un.h>
#include <unistd.h>

#include <atomic>
#include <mutex>
#include <vector>

#include "MbeIpu6UserClient.h"
#include "MbeIpuCamProto.h"

namespace {

static std::atomic<bool> gRunning{true};

static void onSignal(int) {
	gRunning.store(false);
}

static uint64_t hostTimeNs() {
	static mach_timebase_info_data_t tb = {0, 0};
	if (tb.denom == 0) mach_timebase_info(&tb);
	return (mach_absolute_time() * tb.numer) / tb.denom;
}

static inline float clampf(float v, float lo, float hi) {
	return (v < lo) ? lo : ((v > hi) ? hi : v);
}

// ---- 每传感器 ISP profile（P1-A：AWB / CCM / AE）----
// 注意：下表所有数值都是 PROVISIONAL（临时基线），直搬自旧单传感器硬编码路径
// （mbeipu_camd.mm b756cb3），不是实测标定结果。两颗传感器必须各自独立调参。
// 调参入口就是这张表：改完重新编译 daemon 即可，不需要改算法代码。
struct SensorProfile {
    const char *name;
    uint32_t    camId;
    // AE 初值与边界（单位与 resetAeAwb / ISP 控制一致）
    float    initExp;
    float    initGain;
    float    minExp;
    float    maxExp;
    float    minGain;
    float    maxGain;
    // AE 闭环策略
    float    aeTargetLuma;      // 线性（post-BLC）平均亮度目标，0..959 标度
    float    aeDeadband;        // 目标附近死区半宽（小数，0.12 = ±12%）
    float    aeClipFrac;        // 高光裁剪样本比例阈值
    float    aeDamp;            // 对 rawRatio 的比例阻尼
    float    aeMinRatio;        // 单次 AE 步进比例下限
    float    aeMaxRatio;        // 单次 AE 步进比例上限
    // GC8034 离散增益迟滞（GC5035 连续增益不使用）
    bool     aeGainHysteresis;  // false = 回退旧逻辑（立即换档、只升不降）
    uint32_t aeGainHoldUpdates; // 连续多少次 AE 决策（每 2 帧一次）才允许换档
    float    aeGainDownMargin;  // 降档所需曝光余量（0.90 = 需有 10% 余量）
    // AWB 初值与策略
    float    initGainR;
    float    initGainB;
    uint32_t awbMinNeutralSamples; // 中性样本加权计数低于此值则回退灰世界
    float    awbSlowAlpha;         // 稳态慢平滑系数（旧值 0.12）
    float    awbFastAlpha;         // 大色偏/场景切换快平滑系数
    float    awbFastThreshold;     // 目标相对当前增益偏差超过此值启用快平滑
    // CCM：行主序 3x3。当前两颗传感器都先复用旧通用矩阵，仅结构上 per-sensor。
    // 以后用色卡替换的方法：固定曝光/增益与 AWB，在 2-3 种已知光源下拍 24 色卡 RAW，
    // 按传感器拟合 WB-gained 线性 RGB -> 参考线性 sRGB 的 3x3 最小二乘矩阵；
    // 每行归一化使行和≈1 以保持 R=G=B 中性轴，再只替换对应传感器的这 9 个数。
    float    ccm[9];
};

static const SensorProfile kSensorProfiles[] = {
    {
        // Front: GC5035（模拟增益码 0x100..0x1000 = 1.0x..16x，曝光 4..1992）
        "Front GC5035", mbeipu::kMbeIpuCamFront,
        600.0f, 256.0f, 16.0f, 1992.0f, 256.0f, 4096.0f,
        175.0f, 0.12f, 0.04f, 0.35f, 0.75f, 1.35f,
        false, 0u, 1.0f,
        1.65f, 1.35f, 64u, 0.12f, 0.35f, 0.25f,
        {
            // 旧通用 CCM（provisional；非 GC5035 实测标定）
            1.32f, -0.22f, -0.10f,
           -0.14f,  1.26f, -0.12f,
           -0.04f, -0.30f,  1.34f
        }
    },
    {
        // Rear: GC8034（模拟增益档位 0..6 = 1.0x..7.66x，曝光 4..2492 步长 2）
        "Rear GC8034", mbeipu::kMbeIpuCamRear,
        1400.0f, 0.0f, 16.0f, 2492.0f, 0.0f, 6.0f,
        175.0f, 0.12f, 0.04f, 0.35f, 0.75f, 1.35f,
        true, 3u, 0.90f,
        1.85f, 1.75f, 64u, 0.12f, 0.35f, 0.25f,
        {
            // 旧通用 CCM（provisional；非 GC8034 实测标定）
            1.32f, -0.22f, -0.10f,
           -0.14f,  1.26f, -0.12f,
           -0.04f, -0.30f,  1.34f
        }
    }
};

static const SensorProfile &sensorProfileFor(uint32_t camId) {
    for (const SensorProfile &p : kSensorProfiles) {
        if (p.camId == camId) return p;
    }
    return kSensorProfiles[1]; // 旧逻辑：非 Front 一律按 Rear 处理
}

// ---- P1-B: rear GC8034 contrast AF (DW9714) ----
// One-shot contrast AF, enabled for the rear camera only.  The focus score is a
// brightness-normalised Tenengrad energy over the central 56% of the NV12 Y plane.
// State machine: Idle -> Coarse sweep (0..1023, step 96) -> Fine search (peak +/-64,
// step 16) -> Locked.  A new stream starts a fresh one-shot search; a persistent
// scene-signature change or an explicit flags bit2 request restarts.  A manual
// SET_CONTROLS VCM always wins: it stops AF and takes the manual value.
// Initial hint from the vcm_y sweep: peak ~VCM 200 (default 350 is soft); never
// hard-coded — the full 0..1023 coarse sweep decides the peak for each scene.

enum AfState : uint32_t {
	kAfIdle = 0,
	kAfCoarse,
	kAfFine,
	kAfLocked,
	kAfManual,
};

static constexpr uint32_t kAfVcmMin = 0u;
static constexpr uint32_t kAfVcmMax = 1023u;
static constexpr uint32_t kAfCoarseStep = 96u;
static constexpr uint32_t kAfFineStep = 16u;
static constexpr uint32_t kAfFineHalfSpan = 64u;
static constexpr uint32_t kAfSettleFrames = 12u;
static constexpr uint32_t kAfMaxMovesPerRun = 48u;
static constexpr uint32_t kAfSceneCheckEvery = 10u;
static constexpr uint32_t kAfSceneHitsNeeded = 2u;
static constexpr uint64_t kAfCooldownNs = 3000000000ULL;
static constexpr float kAfScoreDeadband = 0.03f;
static constexpr float kAfSceneSigThreshold = 16.0f;

struct AfFrameEval {
	float score = 0.0f;
	float meanLuma = 0.0f;
	float sceneSig[64] = {};
	bool valid = false;
};

static AfFrameEval computeFocusScore(const uint8_t *yPlane, uint32_t width, uint32_t height,
                                     uint32_t strideY) {
	AfFrameEval ev;
	if (!yPlane || width < 32u || height < 32u || strideY < width) return ev;

	// Centre 56% ROI (within the requested 50-60% central region).
	const uint32_t roiW = width * 56u / 100u;
	const uint32_t roiH = height * 56u / 100u;
	const uint32_t roiX = (width - roiW) / 2u;
	const uint32_t roiY = (height - roiH) / 2u;
	const uint32_t roiX1 = roiX + roiW;
	const uint32_t roiY1 = roiY + roiH;

	uint64_t sumG2 = 0; // sum of squared central-difference gradients
	uint64_t sumI = 0;
	uint32_t count = 0;
	uint32_t cellSum[64] = {};
	uint32_t cellCnt[64] = {};

	for (uint32_t y = roiY + 1u; y + 1u < roiY1; y += 2u) {
		const uint8_t *rowC = yPlane + static_cast<size_t>(y) * strideY;
		const uint8_t *rowU = rowC - strideY;
		const uint8_t *rowD = rowC + strideY;
		const uint32_t cy = ((y - roiY) * 8u) / roiH;
		for (uint32_t x = roiX + 1u; x + 1u < roiX1; x += 2u) {
			const int gx = static_cast<int>(rowC[x + 1u]) - static_cast<int>(rowC[x - 1u]);
			const int gy = static_cast<int>(rowD[x]) - static_cast<int>(rowU[x]);
			sumG2 += static_cast<uint64_t>(gx * gx + gy * gy);
			const uint32_t luma = rowC[x];
			sumI += luma;
			++count;
			const uint32_t cx = ((x - roiX) * 8u) / roiW;
			const uint32_t ci = ((cy < 8u ? cy : 7u) * 8u + (cx < 8u ? cx : 7u)) & 63u;
			cellSum[ci] += luma;
			cellCnt[ci] += 1u;
		}
	}
	if (count < 64u) return ev;

	const float mean = static_cast<float>(sumI) / static_cast<float>(count);
	const float normMean = (mean > 16.0f) ? mean : 16.0f;
	ev.score = 1000.0f * (static_cast<float>(sumG2) / static_cast<float>(count)) /
	           (normMean * normMean);
	ev.meanLuma = mean;
	for (uint32_t i = 0; i < 64u; ++i) {
		const float m = cellCnt[i] ? (static_cast<float>(cellSum[i]) / static_cast<float>(cellCnt[i])) : mean;
		ev.sceneSig[i] = m - mean; // global-brightness-invariant structure signature
	}
	ev.valid = true;
	return ev;
}

static float afSceneDistance(const float *a, const float *b) {
	float d = 0.0f;
	for (uint32_t i = 0; i < 64u; ++i) d += fabsf(a[i] - b[i]);
	return d / 64.0f;
}

class ContrastAf {
public:
	AfState state() const { return fState; }

	// Start a fresh one-shot search; returns the first VCM target (kAfVcmMin).
	uint32_t start(uint32_t startVcm, uint64_t nowNs, const char *reason) {
		(void)nowNs;
		fState = kAfCoarse;
		fMoves = 1u; // the initial move to kAfVcmMin below
		fHaveBest = false;
		fBestScore = 0.0f;
		fBestPos = startVcm;
		fProbePos = kAfVcmMin;
		fFinePos = kAfVcmMin;
		fFineHi = kAfVcmMax;
		fSettle = kAfSettleFrames;
		fSceneHits = 0u;
		fFrameCounter = 0u;
		fLockedValid = false;
		fprintf(stderr, "[AF] start reason=%s startVcm=%u range=%u..%u coarseStep=%u fineStep=%u settle=%u\n",
		        reason, startVcm, kAfVcmMin, kAfVcmMax, kAfCoarseStep, kAfFineStep, kAfSettleFrames);
		return fProbePos;
	}

	bool manualOverride() {
		const bool changed = (fState != kAfManual);
		fState = kAfManual;
		fSettle = 0u;
		fSceneHits = 0u;
		return changed;
	}

	void reset() { fState = kAfIdle; fSettle = 0u; }

	// Feed one rear-camera NV12 frame (after fIsp.processFrame). Returns true when
	// a new VCM target should be sent through the existing fDesiredVcm path.
	bool onFrame(const uint8_t *yPlane, uint32_t width, uint32_t height, uint32_t strideY,
	             uint64_t nowNs, uint32_t *outVcm) {
		if (fState == kAfIdle || fState == kAfManual) return false;
		if (fState == kAfLocked) return onLockedFrame(yPlane, width, height, strideY, nowNs, outVcm);

		if (fSettle > 0u) { --fSettle; return false; }
		const AfFrameEval ev = computeFocusScore(yPlane, width, height, strideY);
		if (!ev.valid) return false;

		fprintf(stderr, "[AF] %s vcm=%u score=%.3f luma=%.1f\n",
		        fState == kAfCoarse ? "coarse" : "fine", fProbePos, ev.score, ev.meanLuma);

		if (!fHaveBest || ev.score > fBestScore * (1.0f + kAfScoreDeadband)) {
			fBestScore = ev.score;
			fBestPos = fProbePos;
			fHaveBest = true;
		}

		if (fState == kAfCoarse) {
			const uint32_t next = fProbePos + kAfCoarseStep;
			if (next <= kAfVcmMax) return requestMove(next, outVcm);
			uint32_t hi = fBestPos + kAfFineHalfSpan;
			if (hi > kAfVcmMax) hi = kAfVcmMax;
			const uint32_t lo = (fBestPos > kAfFineHalfSpan) ? (fBestPos - kAfFineHalfSpan) : kAfVcmMin;
			fFineHi = hi;
			fFinePos = lo;
			fState = kAfFine;
			fprintf(stderr, "[AF] coarse done bestVcm=%u bestScore=%.3f -> fine %u..%u step=%u\n",
			        fBestPos, fBestScore, lo, hi, kAfFineStep);
			return requestMove(fFinePos, outVcm);
		}

		// kAfFine
		const uint32_t next = fFinePos + kAfFineStep;
		if (next <= fFineHi) { fFinePos = next; return requestMove(fFinePos, outVcm); }
		if (fFinePos != fFineHi) { fFinePos = fFineHi; return requestMove(fFinePos, outVcm); }

		fprintf(stderr, "[AF] fine done bestVcm=%u bestScore=%.3f\n", fBestPos, fBestScore);
		fState = kAfLocked;
		fSettle = kAfSettleFrames;
		fSceneHits = 0u;
		fFrameCounter = 0u;
		fLockedValid = false;
		if (fBestPos != fProbePos) return requestMove(fBestPos, outVcm);
		fSettle = 0u;
		return false;
	}

private:
	bool requestMove(uint32_t pos, uint32_t *outVcm) {
		if (fMoves >= kAfMaxMovesPerRun) {
			fprintf(stderr, "[AF] abort maxMoves=%u at vcm=%u (locking best=%u)\n",
			        kAfMaxMovesPerRun, fProbePos, fBestPos);
			fState = kAfLocked;
			fSettle = 0u;
			fLockedValid = false;
			fFrameCounter = 0u;
			return false;
		}
		++fMoves;
		fProbePos = pos;
		fSettle = kAfSettleFrames;
		*outVcm = pos;
		return true;
	}

	bool onLockedFrame(const uint8_t *yPlane, uint32_t width, uint32_t height, uint32_t strideY,
	                   uint64_t nowNs, uint32_t *outVcm) {
		if (fSettle > 0u) { --fSettle; return false; }
		const AfFrameEval ev = computeFocusScore(yPlane, width, height, strideY);
		if (!ev.valid) return false;

		if (!fLockedValid) {
			memcpy(fLockedSig, ev.sceneSig, sizeof(fLockedSig));
			fLockedValid = true;
			fFrameCounter = 0u;
			fSceneHits = 0u;
			fLastSearchEndNs = nowNs;
			fprintf(stderr, "[AF] lock vcm=%u score=%.3f luma=%.1f moves=%u\n",
			        fProbePos, ev.score, ev.meanLuma, fMoves);
			return false;
		}

		if ((++fFrameCounter % kAfSceneCheckEvery) != 0u) return false;
		const float dist = afSceneDistance(fLockedSig, ev.sceneSig);
		if (dist > kAfSceneSigThreshold) {
			if (fSceneHits < 255u) ++fSceneHits;
			if (fSceneHits >= kAfSceneHitsNeeded && (nowNs - fLastSearchEndNs) >= kAfCooldownNs) {
				fprintf(stderr, "[AF] scene change dist=%.1f hits=%u -> restart\n", dist, fSceneHits);
				*outVcm = start(fProbePos, nowNs, "scene-change");
				return true;
			}
		} else {
			fSceneHits = 0u;
		}
		return false;
	}

	AfState fState = kAfIdle;
	uint32_t fMoves = 0u;
	bool fHaveBest = false;
	float fBestScore = 0.0f;
	uint32_t fBestPos = 0u;
	uint32_t fProbePos = 0u;
	uint32_t fFinePos = 0u;
	uint32_t fFineHi = 0u;
	uint32_t fSettle = 0u;
	uint32_t fSceneHits = 0u;
	uint32_t fFrameCounter = 0u;
	bool fLockedValid = false;
	float fLockedSig[64] = {};
	uint64_t fLastSearchEndNs = 0u;
};

// ---- Embedded Metal 2 Compute Shader Source (compiled at runtime via MTLDevice) ----
static const char *kMetalSoftIspSource = R"MSL(
#include <metal_stdlib>
using namespace metal;

struct IspParams {
    uint  srcWidth;
    uint  srcHeight;
    uint  srcStrideU16; // stride in uint16_t units
    uint  bayerOrder;   // 0=RGGB, 1=GRBG, 2=GBRG, 3=BGGR
    uint  outWidth;
    uint  outHeight;
    float cropX;
    float cropY;
    float cropW;
    float cropH;
    float blackLevel;   // in 0..1023 space (e.g. 64.0)
    float gainR;
    float gainG;
    float gainB;
    float digitalGain;  // subtle fine exposure trim
    uint  mirrorX;
    float ccm[9];       // per-sensor 3x3 CCM, row-major, populated from SensorProfile
};

struct IspStats {
    atomic_uint sumR;
    atomic_uint sumG;
    atomic_uint sumB;
    atomic_uint cntR;
    atomic_uint cntG;
    atomic_uint cntB;
    atomic_uint sumLuma;
    atomic_uint cntLuma;
    atomic_uint clipCnt;
    // Low-saturation / neutral pixel statistics (weighted 2 for strongly neutral, 1 for weakly neutral)
    atomic_uint sumNeutralR;
    atomic_uint sumNeutralG;
    atomic_uint sumNeutralB;
    atomic_uint cntNeutralR;
    atomic_uint cntNeutralG;
    atomic_uint cntNeutralB;
};

inline uint bayerColor(uint order, uint x, uint y) {
    uint idx = ((y & 1u) << 1) | (x & 1u);
    // 0=R, 1=G, 2=B
    if (order == 0u) return (idx == 0u) ? 0u : ((idx == 3u) ? 2u : 1u); // RGGB
    if (order == 1u) return (idx == 1u) ? 0u : ((idx == 2u) ? 2u : 1u); // GRBG (S5K3L6)
    if (order == 2u) return (idx == 2u) ? 0u : ((idx == 1u) ? 2u : 1u); // GBRG (HI846)
    return (idx == 3u) ? 0u : ((idx == 0u) ? 2u : 1u);                  // BGGR
}

inline float sampleRaw(const device ushort *raw, int x, int y, constant IspParams &p) {
    int cx = clamp(x, 0, int(p.srcWidth) - 1);
    int cy = clamp(y, 0, int(p.srcHeight) - 1);
    float v = float(raw[uint(cy) * p.srcStrideU16 + uint(cx)]) - p.blackLevel;
    return max(v, 0.0f) * (1.0f / (1023.0f - p.blackLevel));
}

// Kernel 1: Fast 8x8 strided stats reduction for AE/AGC + AWB
kernel void softisp_stats(
    const device ushort *raw      [[buffer(0)]],
    constant IspParams  &p        [[buffer(1)]],
    device IspStats     *stats    [[buffer(2)]],
    uint2 gid                     [[thread_position_in_grid]])
{
    uint sx = gid.x * 8u;
    uint sy = gid.y * 8u;
    if (sx >= p.srcWidth || sy >= p.srcHeight) return;

    uint sumLumaLocal = 0u;
    uint cntLumaLocal = 0u;
    uint clipLocal    = 0u;

    // Sample a 2x2 Bayer quad at each 8x8 grid point so R, G and B are all
    // represented in the stats. Sampling only (sx, sy) would always hit the
    // same Bayer phase (8 is even) and leave AWB without channel data.
    for (uint dy = 0u; dy < 2u; ++dy) {
        for (uint dx = 0u; dx < 2u; ++dx) {
            uint x = sx + dx;
            uint y = sy + dy;
            if (x >= p.srcWidth || y >= p.srcHeight) continue;
            uint rawVal = uint(raw[y * p.srcStrideU16 + x]);
            uint lin    = (rawVal > uint(p.blackLevel)) ? (rawVal - uint(p.blackLevel)) : 0u;
            uint c      = bayerColor(p.bayerOrder, x, y);

            if (c == 0u) {
                atomic_fetch_add_explicit(&stats->sumR, lin, memory_order_relaxed);
                atomic_fetch_add_explicit(&stats->cntR, 1u, memory_order_relaxed);
            } else if (c == 1u) {
                atomic_fetch_add_explicit(&stats->sumG, lin, memory_order_relaxed);
                atomic_fetch_add_explicit(&stats->cntG, 1u, memory_order_relaxed);
            } else {
                atomic_fetch_add_explicit(&stats->sumB, lin, memory_order_relaxed);
                atomic_fetch_add_explicit(&stats->cntB, 1u, memory_order_relaxed);
            }

            // Center-weighted metering (middle 60% weighted 2x for natural face/subject exposure)
            bool inCenter = (x > p.srcWidth / 5u && x < (p.srcWidth * 4u) / 5u &&
                             y > p.srcHeight / 5u && y < (p.srcHeight * 4u) / 5u);
            uint w = inCenter ? 2u : 1u;
            sumLumaLocal += lin * w;
            cntLumaLocal += w;
            if (rawVal >= 950u) {
                clipLocal += 1u;
            }
        }
    }
    atomic_fetch_add_explicit(&stats->sumLuma, sumLumaLocal, memory_order_relaxed);
    atomic_fetch_add_explicit(&stats->cntLuma, cntLumaLocal, memory_order_relaxed);
    atomic_fetch_add_explicit(&stats->clipCnt, clipLocal, memory_order_relaxed);
}

// Malvar-He-Cutler 5x5 gradient-corrected linear Debayer at integer sensor coordinates (x, y)
inline float3 debayerMHC(const device ushort *raw, int x, int y, constant IspParams &p) {
    float C  = sampleRaw(raw, x, y, p);
    float N1 = sampleRaw(raw, x, y - 1, p);
    float S1 = sampleRaw(raw, x, y + 1, p);
    float W1 = sampleRaw(raw, x - 1, y, p);
    float E1 = sampleRaw(raw, x + 1, y, p);

    float NW = sampleRaw(raw, x - 1, y - 1, p);
    float NE = sampleRaw(raw, x + 1, y - 1, p);
    float SW = sampleRaw(raw, x - 1, y + 1, p);
    float SE = sampleRaw(raw, x + 1, y + 1, p);

    float N2 = sampleRaw(raw, x, y - 2, p);
    float S2 = sampleRaw(raw, x, y + 2, p);
    float W2 = sampleRaw(raw, x - 2, y, p);
    float E2 = sampleRaw(raw, x + 2, y, p);

    uint col = bayerColor(p.bayerOrder, uint(x), uint(y));
    float r, g, b;

    if (col == 0u) {
        // R pixel
        r = C;
        g = (4.0f * C + 2.0f * (N1 + S1 + W1 + E1) - (N2 + S2 + W2 + E2)) * 0.125f;
        b = (6.0f * C + 2.0f * (NW + NE + SW + SE) - 1.5f * (N2 + S2 + W2 + E2)) * 0.125f;
    } else if (col == 2u) {
        // B pixel
        b = C;
        g = (4.0f * C + 2.0f * (N1 + S1 + W1 + E1) - (N2 + S2 + W2 + E2)) * 0.125f;
        r = (6.0f * C + 2.0f * (NW + NE + SW + SE) - 1.5f * (N2 + S2 + W2 + E2)) * 0.125f;
    } else {
        // G pixel: determine whether horizontal neighbors are R or B
        g = C;
        uint rightCol = bayerColor(p.bayerOrder, uint(x + 1), uint(y));
        float hVal = (5.0f * C + 4.0f * (W1 + E1) - (NW + NE + SW + SE + W2 + E2) + 0.5f * (N2 + S2)) * 0.125f;
        float vVal = (5.0f * C + 4.0f * (N1 + S1) - (NW + NE + SW + SE + N2 + S2) + 0.5f * (W2 + E2)) * 0.125f;
        if (rightCol == 0u) {
            r = hVal;
            b = vVal;
        } else {
            b = hVal;
            r = vVal;
        }
    }
    return max(float3(r, g, b), float3(0.0f));
}

inline float3 applyColorPipeline(float3 rgb, constant IspParams &p) {
    // 1. White balance + gentle digital gain
    rgb.r *= p.gainR * p.digitalGain;
    rgb.g *= p.gainG * p.digitalGain;
    rgb.b *= p.gainB * p.digitalGain;

    // 2. 3x3 Color Correction Matrix injected per sensor via IspParams.ccm (row-major)
    float3 ccm;
    ccm.r = p.ccm[0] * rgb.r + p.ccm[1] * rgb.g + p.ccm[2] * rgb.b;
    ccm.g = p.ccm[3] * rgb.r + p.ccm[4] * rgb.g + p.ccm[5] * rgb.b;
    ccm.b = p.ccm[6] * rgb.r + p.ccm[7] * rgb.g + p.ccm[8] * rgb.b;
    ccm = clamp(ccm, 0.0f, 1.0f);

    // 3. sRGB electro-optical transfer function
    float3 low  = 12.92f * ccm;
    float3 high = 1.055f * pow(max(ccm, float3(0.00001f)), float3(1.0f / 2.4f)) - 0.055f;
    float3 srgb = select(high, low, ccm <= float3(0.0031308f));
    return clamp(srgb, 0.0f, 1.0f);
}

inline float3 evalOutRgb(const device ushort *raw, uint ox, uint oy, constant IspParams &p) {
    uint effOx = p.mirrorX ? (p.outWidth - 1u - ox) : ox;
    float fx = p.cropX + (float(effOx) + 0.5f) * (p.cropW / float(p.outWidth));
    float fy = p.cropY + (float(oy)    + 0.5f) * (p.cropH / float(p.outHeight));
    int ix = clamp(int(fx), 2, int(p.srcWidth) - 3);
    int iy = clamp(int(fy), 2, int(p.srcHeight) - 3);
    // 2-tap anti-aliased sample for crisp downscale without aliasing shimmer
    float3 c0 = debayerMHC(raw, ix, iy, p);
    float3 c1 = debayerMHC(raw, min(ix + 1, int(p.srcWidth) - 3), min(iy + 1, int(p.srcHeight) - 3), p);
    return applyColorPipeline(0.5f * (c0 + c1), p);
}

// Kernel 2: Output 2x2 pixel block directly into NV12 (BT.709 video range Y + interleaved CbCr)
kernel void softisp_debayer_nv12(
    const device ushort *raw    [[buffer(0)]],
    constant IspParams  &p      [[buffer(1)]],
    device uchar        *outY   [[buffer(2)]],
    device uchar2       *outUV  [[buffer(3)]],
    uint2 gid                   [[thread_position_in_grid]])
{
    uint ox = gid.x * 2u;
    uint oy = gid.y * 2u;
    if (ox + 1u >= p.outWidth || oy + 1u >= p.outHeight) return;

    float3 rgb00 = evalOutRgb(raw, ox,      oy,      p);
    float3 rgb10 = evalOutRgb(raw, ox + 1u, oy,      p);
    float3 rgb01 = evalOutRgb(raw, ox,      oy + 1u, p);
    float3 rgb11 = evalOutRgb(raw, ox + 1u, oy + 1u, p);

    // BT.709 video range: Y = 16 + 219*(0.2126 R + 0.7152 G + 0.0722 B)
    auto toY = [](float3 c) -> uchar {
        float y = 16.0f + 219.0f * (0.2126f * c.r + 0.7152f * c.g + 0.0722f * c.b);
        return uchar(clamp(y + 0.5f, 16.0f, 235.0f));
    };

    outY[oy * p.outWidth + ox]              = toY(rgb00);
    outY[oy * p.outWidth + (ox + 1u)]       = toY(rgb10);
    outY[(oy + 1u) * p.outWidth + ox]       = toY(rgb01);
    outY[(oy + 1u) * p.outWidth + (ox + 1u)] = toY(rgb11);

    float3 avg = 0.25f * (rgb00 + rgb10 + rgb01 + rgb11);
    float cb = 128.0f + 224.0f * (-0.1146f * avg.r - 0.3854f * avg.g + 0.5000f * avg.b);
    float cr = 128.0f + 224.0f * ( 0.5000f * avg.r - 0.4542f * avg.g - 0.0458f * avg.b);
    outUV[gid.y * (p.outWidth / 2u) + gid.x] = uchar2(
        uchar(clamp(cb + 0.5f, 16.0f, 240.0f)),
        uchar(clamp(cr + 0.5f, 16.0f, 240.0f))
    );
}
)MSL";

struct IspParamsCpu {
	uint32_t srcWidth;
	uint32_t srcHeight;
	uint32_t srcStrideU16;
	uint32_t bayerOrder;
	uint32_t outWidth;
	uint32_t outHeight;
	float    cropX;
	float    cropY;
	float    cropW;
	float    cropH;
	float    blackLevel;
	float    gainR;
	float    gainG;
	float    gainB;
	float    digitalGain;
	uint32_t mirrorX;
	float    ccm[9]; // must stay layout-identical to MSL IspParams
};

struct IspStatsCpu {
	uint32_t sumR, sumG, sumB;
	uint32_t cntR, cntG, cntB;
	uint32_t sumLuma, cntLuma, clipCnt;
	uint32_t sumNeutralR, sumNeutralG, sumNeutralB;
	uint32_t cntNeutralR, cntNeutralG, cntNeutralB;
};

// These sizes mirror the MSL structs above (all fields are 4-byte scalars or float arrays).
static_assert(sizeof(IspParamsCpu) == 100, "IspParamsCpu layout must match MSL IspParams");
static_assert(sizeof(IspStatsCpu) == 60, "IspStatsCpu layout must match MSL IspStats");

// ---- Metal 2 SoftISP Engine (with seamless CPU fallback) ----
class SoftIspEngine {
public:
	bool init() {
		@autoreleasepool {
			fDevice = MTLCreateSystemDefaultDevice();
			if (!fDevice) {
				fprintf(stderr, "[ISP] Metal device unavailable — using CPU SoftISP fallback\n");
				return true;
			}
			fQueue = [fDevice newCommandQueue];
			NSError *err = nil;
			NSString *src = [NSString stringWithUTF8String:kMetalSoftIspSource];
			id<MTLLibrary> lib = [fDevice newLibraryWithSource:src options:nil error:&err];
			if (!lib) {
				fprintf(stderr, "[ISP] Metal shader compile failed: %s — using CPU fallback\n",
				        err ? [[err localizedDescription] UTF8String] : "unknown");
				fDevice = nil;
				fQueue  = nil;
				return true;
			}
			id<MTLFunction> fnStats = [lib newFunctionWithName:@"softisp_stats"];
			id<MTLFunction> fnDebay = [lib newFunctionWithName:@"softisp_debayer_nv12"];
			fPipeStats = [fDevice newComputePipelineStateWithFunction:fnStats error:&err];
			fPipeDebay = [fDevice newComputePipelineStateWithFunction:fnDebay error:&err];
			if (!fPipeStats || !fPipeDebay) {
				fprintf(stderr, "[ISP] Metal pipeline creation failed: %s\n",
				        err ? [[err localizedDescription] UTF8String] : "unknown");
				fDevice = nil;
				return true;
			}
			fStatsBuf = [fDevice newBufferWithLength:sizeof(IspStatsCpu)
			                                 options:MTLResourceStorageModeShared];
			fUseMetal = true;
			fprintf(stderr, "[ISP] Metal 2 SoftISP initialized on GPU: %s\n",
			        [[fDevice name] UTF8String]);
		}
		return true;
	}

	bool isMetal() const { return fUseMetal; }

	bool processFrame(const uint8_t *rawSlot, uint32_t slotBytes,
	                  const IspParamsCpu &params,
	                  uint8_t *outNv12, IspStatsCpu *outStats) {
		if (fUseMetal) {
			return processMetal(rawSlot, slotBytes, params, outNv12, outStats);
		}
		return processCpu(rawSlot, params, outNv12, outStats);
	}

private:
	bool processMetal(const uint8_t *rawSlot, uint32_t slotBytes,
	                  const IspParamsCpu &params,
	                  uint8_t *outNv12, IspStatsCpu *outStats) {
		@autoreleasepool {
			const uint32_t yBytes  = params.outWidth * params.outHeight;
			const uint32_t uvBytes = yBytes / 2u;

			// Reuse shared Metal staging buffers if sizes match
			if (!fOutYBuf || [fOutYBuf length] < yBytes) {
				fOutYBuf  = [fDevice newBufferWithLength:yBytes  options:MTLResourceStorageModeShared];
				fOutUVBuf = [fDevice newBufferWithLength:uvBytes options:MTLResourceStorageModeShared];
			}

			// Try zero-copy Metal wrapping of page-aligned IOKit DMA slot; fallback to shared copy if rejected
			id<MTLBuffer> rawBuf = nil;
			if ((reinterpret_cast<uintptr_t>(rawSlot) & 0xFFFu) == 0 && (slotBytes & 0xFFFu) == 0) {
				rawBuf = [fDevice newBufferWithBytesNoCopy:const_cast<uint8_t *>(rawSlot)
				                                    length:slotBytes
				                                   options:MTLResourceStorageModeShared
				                               deallocator:nil];
			}
			if (!rawBuf) {
				if (!fRawStagingBuf || [fRawStagingBuf length] < slotBytes) {
					fRawStagingBuf = [fDevice newBufferWithLength:slotBytes
					                                      options:MTLResourceStorageModeShared];
				}
				memcpy([fRawStagingBuf contents], rawSlot, slotBytes);
				rawBuf = fRawStagingBuf;
			}

			memset([fStatsBuf contents], 0, sizeof(IspStatsCpu));

			id<MTLCommandBuffer> cmd = [fQueue commandBuffer];

			// Pass 1: Stats reduction
			{
				id<MTLComputeCommandEncoder> enc = [cmd computeCommandEncoder];
				[enc setComputePipelineState:fPipeStats];
				[enc setBuffer:rawBuf offset:0 atIndex:0];
				[enc setBytes:&params length:sizeof(params) atIndex:1];
				[enc setBuffer:fStatsBuf offset:0 atIndex:2];
				MTLSize grid = MTLSizeMake((params.srcWidth + 7u) / 8u, (params.srcHeight + 7u) / 8u, 1);
				MTLSize tg   = MTLSizeMake(16, 16, 1);
				[enc dispatchThreads:grid threadsPerThreadgroup:tg];
				[enc endEncoding];
			}

			// Pass 2: Malvar-He-Cutler 5x5 Debayer + CCM + sRGB + BT.709 NV12
			{
				id<MTLComputeCommandEncoder> enc = [cmd computeCommandEncoder];
				[enc setComputePipelineState:fPipeDebay];
				[enc setBuffer:rawBuf offset:0 atIndex:0];
				[enc setBytes:&params length:sizeof(params) atIndex:1];
				[enc setBuffer:fOutYBuf offset:0 atIndex:2];
				[enc setBuffer:fOutUVBuf offset:0 atIndex:3];
				MTLSize grid = MTLSizeMake(params.outWidth / 2u, params.outHeight / 2u, 1);
				MTLSize tg   = MTLSizeMake(16, 16, 1);
				[enc dispatchThreads:grid threadsPerThreadgroup:tg];
				[enc endEncoding];
			}

			[cmd commit];
			[cmd waitUntilCompleted];

			if (outStats) {
				memcpy(outStats, [fStatsBuf contents], sizeof(IspStatsCpu));
			}
			memcpy(outNv12,          [fOutYBuf contents],  yBytes);
			memcpy(outNv12 + yBytes, [fOutUVBuf contents], uvBytes);
			return true;
		}
	}

	static inline int bayerCol(uint32_t order, uint32_t x, uint32_t y) {
		static const int kPat[4][4] = {
			{0, 1, 1, 2}, {1, 0, 2, 1}, {1, 2, 0, 1}, {2, 1, 1, 0}
		};
		return kPat[order & 3u][((y & 1u) << 1) | (x & 1u)];
	}

	bool processCpu(const uint8_t *rawSlot, const IspParamsCpu &p,
	                uint8_t *outNv12, IspStatsCpu *outStats) {
		const uint16_t *raw = reinterpret_cast<const uint16_t *>(rawSlot);
		IspStatsCpu st {};
		for (uint32_t y = 0; y < p.srcHeight; y += 8u) {
			for (uint32_t x = 0; x < p.srcWidth; x += 8u) {
				uint32_t qSumR = 0u, qSumG = 0u, qSumB = 0u;
				uint32_t qCntR = 0u, qCntG = 0u, qCntB = 0u;
				bool     qClip = false;
				for (uint32_t dy = 0u; dy < 2u; ++dy) {
					for (uint32_t dx = 0u; dx < 2u; ++dx) {
						uint32_t sx = x + dx;
						uint32_t sy = y + dy;
						if (sx >= p.srcWidth || sy >= p.srcHeight) continue;
						uint32_t rv  = raw[sy * p.srcStrideU16 + sx];
						uint32_t lin = (rv > static_cast<uint32_t>(p.blackLevel)) ? (rv - static_cast<uint32_t>(p.blackLevel)) : 0u;
						int c = bayerCol(p.bayerOrder, sx, sy);
						if (c == 0)      { qSumR += lin; qCntR++; }
						else if (c == 1) { qSumG += lin; qCntG++; }
						else             { qSumB += lin; qCntB++; }
						st.sumLuma += lin; st.cntLuma++;
						if (rv >= 950u) { st.clipCnt++; qClip = true; }
					}
				}
				st.sumR += qSumR; st.cntR += qCntR;
				st.sumG += qSumG; st.cntG += qCntG;
				st.sumB += qSumB; st.cntB += qCntB;
				// Mirror softisp_stats neutral-pixel statistics (keep thresholds/weights in sync):
				// judge neutrality in current WB-gained space and exclude clipped quads.
				if (!qClip && qCntR == 1u && qCntG == 2u && qCntB == 1u) {
					float rAvg = static_cast<float>(qSumR);
					float gAvg = 0.5f * static_cast<float>(qSumG);
					float bAvg = static_cast<float>(qSumB);
					float wr = rAvg * p.gainR;
					float wg = gAvg * p.gainG;
					float wb = bAvg * p.gainB;
					float mn = wr < wg ? wr : wg;
					mn = mn < wb ? mn : wb;
					float mx = wr > wg ? wr : wg;
					mx = mx > wb ? mx : wb;
					if (mn > 1.0f) {
						float ratio = mx / mn;
						uint32_t nw = (ratio <= 1.2f) ? 2u : ((ratio <= 1.5f) ? 1u : 0u);
						if (nw > 0u) {
							st.sumNeutralR += qSumR * nw;
							st.sumNeutralG += qSumG * nw;
							st.sumNeutralB += qSumB * nw;
							st.cntNeutralR += qCntR * nw;
							st.cntNeutralG += qCntG * nw;
							st.cntNeutralB += qCntB * nw;
						}
					}
				}
			}
		}
		if (outStats) *outStats = st;

		const float invSpan = 1.0f / (1023.0f - p.blackLevel);
		auto sample = [&](int x, int y) -> float {
			if (x < 0) x = 0; else if (x >= static_cast<int>(p.srcWidth)) x = p.srcWidth - 1;
			if (y < 0) y = 0; else if (y >= static_cast<int>(p.srcHeight)) y = p.srcHeight - 1;
			float v = static_cast<float>(raw[y * p.srcStrideU16 + x]) - p.blackLevel;
			return (v > 0.0f) ? (v * invSpan) : 0.0f;
		};
		auto evalRgb = [&](uint32_t ox, uint32_t oy, float &rOut, float &gOut, float &bOut) {
			uint32_t eox = p.mirrorX ? (p.outWidth - 1u - ox) : ox;
			int ix = static_cast<int>(p.cropX + (eox + 0.5f) * (p.cropW / p.outWidth));
			int iy = static_cast<int>(p.cropY + (oy  + 0.5f) * (p.cropH / p.outHeight));
			int col = bayerCol(p.bayerOrder, ix, iy);
			float r = 0, g = 0, b = 0;
			if (col == 0) {
				r = sample(ix, iy);
				g = 0.25f * (sample(ix - 1, iy) + sample(ix + 1, iy) + sample(ix, iy - 1) + sample(ix, iy + 1));
				b = 0.25f * (sample(ix - 1, iy - 1) + sample(ix + 1, iy - 1) + sample(ix - 1, iy + 1) + sample(ix + 1, iy + 1));
			} else if (col == 2) {
				b = sample(ix, iy);
				g = 0.25f * (sample(ix - 1, iy) + sample(ix + 1, iy) + sample(ix, iy - 1) + sample(ix, iy + 1));
				r = 0.25f * (sample(ix - 1, iy - 1) + sample(ix + 1, iy - 1) + sample(ix - 1, iy + 1) + sample(ix + 1, iy + 1));
			} else {
				g = sample(ix, iy);
				float h = 0.5f * (sample(ix - 1, iy) + sample(ix + 1, iy));
				float v = 0.5f * (sample(ix, iy - 1) + sample(ix, iy + 1));
				if (bayerCol(p.bayerOrder, ix + 1, iy) == 0) { r = h; b = v; } else { b = h; r = v; }
			}
			// CPU fallback keeps the original CPU color path: WB gains + gamma 2.2, no CCM.
			// p.ccm is populated for both paths but only the Metal shader applies it; if CPU
			// output ever needs GPU parity, apply the 3x3 CCM here between gain and gamma.
			r *= p.gainR * p.digitalGain;
			g *= p.gainG * p.digitalGain;
			b *= p.gainB * p.digitalGain;
			rOut = powf(clampf(r, 0.0f, 1.0f), 1.0f / 2.2f);
			gOut = powf(clampf(g, 0.0f, 1.0f), 1.0f / 2.2f);
			bOut = powf(clampf(b, 0.0f, 1.0f), 1.0f / 2.2f);
		};

		uint8_t *outY  = outNv12;
		uint8_t *outUV = outNv12 + p.outWidth * p.outHeight;
		for (uint32_t oy = 0; oy < p.outHeight; oy += 2u) {
			for (uint32_t ox = 0; ox < p.outWidth; ox += 2u) {
				float r[4], g[4], b[4];
				evalRgb(ox,      oy,      r[0], g[0], b[0]);
				evalRgb(ox + 1u, oy,      r[1], g[1], b[1]);
				evalRgb(ox,      oy + 1u, r[2], g[2], b[2]);
				evalRgb(ox + 1u, oy + 1u, r[3], g[3], b[3]);
				auto toY = [](float R, float G, float B) -> uint8_t {
					return static_cast<uint8_t>(clampf(16.0f + 219.0f * (0.2126f * R + 0.7152f * G + 0.0722f * B) + 0.5f, 16.0f, 235.0f));
				};
				outY[oy * p.outWidth + ox]               = toY(r[0], g[0], b[0]);
				outY[oy * p.outWidth + (ox + 1u)]        = toY(r[1], g[1], b[1]);
				outY[(oy + 1u) * p.outWidth + ox]        = toY(r[2], g[2], b[2]);
				outY[(oy + 1u) * p.outWidth + (ox + 1u)] = toY(r[3], g[3], b[3]);
				float aR = 0.25f * (r[0] + r[1] + r[2] + r[3]);
				float aG = 0.25f * (g[0] + g[1] + g[2] + g[3]);
				float aB = 0.25f * (b[0] + b[1] + b[2] + b[3]);
				uint32_t uvIdx = ((oy / 2u) * (p.outWidth / 2u) + (ox / 2u)) * 2u;
				outUV[uvIdx + 0u] = static_cast<uint8_t>(clampf(128.0f + 224.0f * (-0.1146f * aR - 0.3854f * aG + 0.5000f * aB) + 0.5f, 16.0f, 240.0f));
				outUV[uvIdx + 1u] = static_cast<uint8_t>(clampf(128.0f + 224.0f * ( 0.5000f * aR - 0.4542f * aG - 0.0458f * aB) + 0.5f, 16.0f, 240.0f));
			}
		}
		return true;
	}

	bool                        fUseMetal = false;
	id<MTLDevice>               fDevice   = nil;
	id<MTLCommandQueue>         fQueue    = nil;
	id<MTLComputePipelineState> fPipeStats = nil;
	id<MTLComputePipelineState> fPipeDebay = nil;
	id<MTLBuffer>               fStatsBuf  = nil;
	id<MTLBuffer>               fOutYBuf   = nil;
	id<MTLBuffer>               fOutUVBuf  = nil;
	id<MTLBuffer>               fRawStagingBuf = nil;
};

// ---- Kernel IOKit Driver Session ----
class KernelCamDriver {
public:
	~KernelCamDriver() { closeDriver(); }

	bool openAndAuth(const char *fwPath) {
		if (fConn != IO_OBJECT_NULL) return true;
		CFMutableDictionaryRef matching = IOServiceMatching("MbeIpu6Cam");
		if (!matching) return false;
		io_service_t svc = IOServiceGetMatchingService(kIOMainPortDefault, matching);
		if (svc == IO_OBJECT_NULL) {
			fprintf(stderr, "[CAMD] MbeIpu6Cam service not found\n");
			return false;
		}
		kern_return_t kr = IOServiceOpen(svc, mach_task_self(), 0, &fConn);
		IOObjectRelease(svc);
		if (kr != KERN_SUCCESS) {
			fprintf(stderr, "[CAMD] IOServiceOpen failed: 0x%x\n", kr);
			fConn = IO_OBJECT_NULL;
			return false;
		}

		// Check if already CSE authenticated
		mbeipu::MbeIpuStatusOut st {};
		size_t outSz = sizeof(st);
		if (IOConnectCallMethod(fConn, mbeipu::kMbeIpuSelGetStatus, nullptr, 0, nullptr, 0,
		                        nullptr, nullptr, &st, &outSz) == KERN_SUCCESS && st.cseAuthed) {
			fprintf(stderr, "[CAMD] IPU6EP already CSE-authenticated (SEC_CTL=0x%08x)\n", st.securityCtl);
			return true;
		}

		// Upload firmware & authenticate
		FILE *fp = fopen(fwPath, "rb");
		if (!fp) {
			fprintf(stderr, "[CAMD] cannot open firmware %s\n", fwPath);
			return false;
		}
		fseek(fp, 0, SEEK_END);
		long fsz = ftell(fp);
		fseek(fp, 0, SEEK_SET);
		if (fsz < 64 || static_cast<uint64_t>(fsz) > mbeipu::kMbeIpuMaxFwSize) {
			fclose(fp);
			return false;
		}
		std::vector<uint8_t> fw(static_cast<size_t>(fsz));
		if (fread(fw.data(), 1, fw.size(), fp) != fw.size()) {
			fclose(fp);
			return false;
		}
		fclose(fp);

		uint32_t off = 0;
		const uint32_t total = static_cast<uint32_t>(fw.size());
		while (off < total) {
			uint32_t chunk = (total - off > mbeipu::kMbeIpuFwChunkMax) ? mbeipu::kMbeIpuFwChunkMax : (total - off);
			uint64_t sc[2] = { off, total };
			kr = IOConnectCallMethod(fConn, mbeipu::kMbeIpuSelLoadFwChunk,
			                         sc, 2, fw.data() + off, chunk,
			                         nullptr, nullptr, nullptr, nullptr);
			if (kr != KERN_SUCCESS) {
				fprintf(stderr, "[CAMD] LoadFwChunk failed at %u: 0x%x\n", off, kr);
				return false;
			}
			off += chunk;
		}

		outSz = sizeof(st);
		kr = IOConnectCallMethod(fConn, mbeipu::kMbeIpuSelAuthFw, nullptr, 0, nullptr, 0,
		                         nullptr, nullptr, &st, &outSz);
		if (kr != KERN_SUCCESS) {
			fprintf(stderr, "[CAMD] AuthFw failed: 0x%x\n", kr);
			return false;
		}
		fprintf(stderr, "[CAMD] IPU6EP CSE authentication PASS (pkgDate=0x%08x)\n", st.fwPkgDate);
		return true;
	}

	bool startStream(uint32_t camId, uint32_t exposure, uint32_t gain, uint32_t vcmPos,
	                 mbeipu::MbeIpuStreamInfoOut *outInfo) {
		if (fConn == IO_OBJECT_NULL) return false;
		unmapRing();
		uint64_t sc[5] = { camId, 0u /*binned for rear = 30fps*/, exposure, gain, vcmPos };
		mbeipu::MbeIpuStreamInfoOut info {};
		size_t outSz = sizeof(info);
		kern_return_t kr = IOConnectCallMethod(fConn, mbeipu::kMbeIpuSelStreamStart,
		                                       sc, 5, nullptr, 0,
		                                       nullptr, nullptr, &info, &outSz);
		if (kr != KERN_SUCCESS || info.error != 0) {
			fprintf(stderr, "[CAMD] StreamStart cam=%u failed: kr=0x%x stage=%u err=%u\n",
			        camId, kr, info.stage, info.error);
			return false;
		}

		mach_vm_address_t addr = 0;
		mach_vm_size_t    sz   = 0;
		kr = IOConnectMapMemory64(fConn, mbeipu::kMbeIpuMemTypeRingBuf, mach_task_self(),
		                          &addr, &sz, kIOMapAnywhere | kIOMapReadOnly);
		if (kr != KERN_SUCCESS || addr == 0 || sz < info.slotStride * info.numSlots) {
			fprintf(stderr, "[CAMD] IOConnectMapMemory64 failed: kr=0x%x sz=%llu\n",
			        kr, static_cast<unsigned long long>(sz));
			stopStream(false);
			return false;
		}
		fRingAddr   = addr;
		fRingBytes  = static_cast<size_t>(sz);
		fStreamInfo = info;
		fStreaming  = true;
		if (outInfo) *outInfo = info;
		fprintf(stderr, "[CAMD] Stream STARTED cam=%u %ux%u (mapped %zu B zero-copy ring)\n",
		        camId, info.width, info.height, fRingBytes);
		return true;
	}

	bool waitNextFrame(uint32_t timeoutMs, mbeipu::MbeIpuFrameReadyOut *out) {
		if (!fStreaming || fConn == IO_OBJECT_NULL) return false;
		uint64_t sc[1] = { timeoutMs };
		size_t outSz = sizeof(*out);
		kern_return_t kr = IOConnectCallMethod(fConn, mbeipu::kMbeIpuSelStreamWaitFrame,
		                                       sc, 1, nullptr, 0,
		                                       nullptr, nullptr, out, &outSz);
		return (kr == KERN_SUCCESS && out->error == 0);
	}

	void setControls(uint32_t exposure, uint32_t gain, uint32_t vcmPos) {
		if (!fStreaming || fConn == IO_OBJECT_NULL) return;
		uint64_t sc[3] = { exposure, gain, vcmPos };
		(void)IOConnectCallMethod(fConn, mbeipu::kMbeIpuSelStreamSetControls,
		                          sc, 3, nullptr, 0, nullptr, nullptr, nullptr, nullptr);
	}

	void stopStream(bool stopIsysToo) {
		unmapRing();
		if (fConn != IO_OBJECT_NULL && (fStreaming || stopIsysToo)) {
			uint64_t sc[1] = { stopIsysToo ? 1ULL : 0ULL };
			mbeipu::MbeIpuStatusOut st {};
			size_t outSz = sizeof(st);
			(void)IOConnectCallMethod(fConn, mbeipu::kMbeIpuSelStreamStop,
			                          sc, 1, nullptr, 0, nullptr, nullptr, &st, &outSz);
		}
		if (fStreaming) {
			fprintf(stderr, "[CAMD] Stream STOPPED (stopIsys=%d)\n", stopIsysToo ? 1 : 0);
		}
		fStreaming = false;
	}

	void closeDriver() {
		stopStream(true);
		if (fConn != IO_OBJECT_NULL) {
			IOServiceClose(fConn);
			fConn = IO_OBJECT_NULL;
		}
	}

	const uint8_t *slotPtr(uint32_t slotIdx) const {
		if (!fRingAddr || slotIdx >= fStreamInfo.numSlots) return nullptr;
		return reinterpret_cast<const uint8_t *>(fRingAddr) + static_cast<size_t>(slotIdx) * fStreamInfo.slotStride;
	}

	const mbeipu::MbeIpuStreamInfoOut &streamInfo() const { return fStreamInfo; }
	bool isStreaming() const { return fStreaming; }

private:
	void unmapRing() {
		if (fRingAddr && fConn != IO_OBJECT_NULL) {
			IOConnectUnmapMemory64(fConn, mbeipu::kMbeIpuMemTypeRingBuf, mach_task_self(), fRingAddr);
		}
		fRingAddr  = 0;
		fRingBytes = 0;
	}

	io_connect_t                fConn       = IO_OBJECT_NULL;
	mach_vm_address_t           fRingAddr   = 0;
	size_t                      fRingBytes  = 0;
	mbeipu::MbeIpuStreamInfoOut fStreamInfo {};
	bool                        fStreaming  = false;
};

// ---- Socket Client Tracking ----
struct CamClient {
	int      fd        = -1;
	bool     streaming = false;
	uint32_t camId     = 0;
	uint32_t outWidth  = 1280;
	uint32_t outHeight = 720;
	uint32_t vcmPos    = 350;
	uint32_t flags     = 0;
	uint32_t manualExp = 0;
	uint64_t activateSeq = 0;
};

static bool sendAll(int fd, const void *buf, size_t len) {
	const uint8_t *p = static_cast<const uint8_t *>(buf);
	size_t sent = 0;
	while (sent < len) {
		ssize_t n = send(fd, p + sent, len - sent, MSG_NOSIGNAL);
		if (n > 0) {
			sent += static_cast<size_t>(n);
		} else if (n < 0 && errno == EINTR) {
			continue;
		} else if (n < 0 && (errno == EAGAIN || errno == EWOULDBLOCK)) {
			// Slow client — wait briefly (up to 15 ms) then drop frame rather than stalling daemon
			struct pollfd pfd { fd, POLLOUT, 0 };
			if (poll(&pfd, 1, 15) <= 0) return false;
		} else {
			return false;
		}
	}
	return true;
}

class CamDaemon {
public:
	int run(const char *fwPath) {
		fFwPath = fwPath;
		// Metal is initialized lazily when the first stream starts: the daemon
		// launches at boot before WindowServer/GPU is ready for a root process.

		// Pre-authenticate IPU6EP firmware once if driver is already loaded
		(void)fDrv.openAndAuth(fFwPath.c_str());

		if (!openListenSocket()) {
			return 1;
		}
		fprintf(stderr, "[CAMD] Listening on %s (ready for CMIOExtension & MbeIpu6Camera.app)\n",
		        mbeipu::kMbeCamSocketPath);

		pthread_t capThread {};
		pthread_create(&capThread, nullptr, &CamDaemon::captureThreadThunk, this);

		while (gRunning.load()) {
			pollClients();
		}

		pthread_join(capThread, nullptr);
		closeAllClients();
		if (fListenFd >= 0) {
			close(fListenFd);
			unlink(mbeipu::kMbeCamSocketPath);
		}
		fDrv.closeDriver();
		fprintf(stderr, "[CAMD] Shutdown complete.\n");
		return 0;
	}

private:
	bool openListenSocket() {
		unlink(mbeipu::kMbeCamSocketPath);
		fListenFd = socket(AF_UNIX, SOCK_STREAM, 0);
		if (fListenFd < 0) {
			perror("[CAMD] socket");
			return false;
		}
		int fl = fcntl(fListenFd, F_GETFL, 0);
		fcntl(fListenFd, F_SETFL, fl | O_NONBLOCK);

		struct sockaddr_un addr {};
		addr.sun_family = AF_UNIX;
		snprintf(addr.sun_path, sizeof(addr.sun_path), "%s", mbeipu::kMbeCamSocketPath);
		if (bind(fListenFd, reinterpret_cast<struct sockaddr *>(&addr), sizeof(addr)) != 0) {
			perror("[CAMD] bind");
			close(fListenFd);
			fListenFd = -1;
			return false;
		}
		// Allow sandboxed _cmiodalassistants CMIOExtension & GUI app to connect
		chmod(mbeipu::kMbeCamSocketPath, 0666);
		if (listen(fListenFd, 16) != 0) {
			perror("[CAMD] listen");
			close(fListenFd);
			fListenFd = -1;
			return false;
		}
		return true;
	}

	void pollClients() {
		std::vector<struct pollfd> pfds;
		{
			std::lock_guard<std::mutex> lk(fClientsMtx);
			pfds.push_back({ fListenFd, POLLIN, 0 });
			for (const auto &c : fClients) {
				pfds.push_back({ c.fd, POLLIN, 0 });
			}
		}
		int r = poll(pfds.data(), static_cast<nfds_t>(pfds.size()), 50);
		if (r <= 0) return;

		if (pfds[0].revents & POLLIN) {
			while (true) {
				int cfd = accept(fListenFd, nullptr, nullptr);
				if (cfd < 0) break;
				int fl = fcntl(cfd, F_GETFL, 0);
				fcntl(cfd, F_SETFL, fl | O_NONBLOCK);
				int nosig = 1;
				setsockopt(cfd, SOL_SOCKET, SO_NOSIGPIPE, &nosig, sizeof(nosig));
				int sndbuf = 4 * 1024 * 1024;
				setsockopt(cfd, SOL_SOCKET, SO_SNDBUF, &sndbuf, sizeof(sndbuf));
				std::lock_guard<std::mutex> lk(fClientsMtx);
				CamClient nc;
				nc.fd = cfd;
				fClients.push_back(nc);
			}
		}

		std::lock_guard<std::mutex> lk(fClientsMtx);
		for (size_t i = 1; i < pfds.size() && (i - 1) < fClients.size(); ++i) {
			if (pfds[i].revents & (POLLHUP | POLLERR | POLLNVAL)) {
				close(fClients[i - 1].fd);
				fClients[i - 1].fd = -1;
				continue;
			}
			if (pfds[i].revents & POLLIN) {
				mbeipu::MbeCamClientCmd cmd {};
				ssize_t n = recv(fClients[i - 1].fd, &cmd, sizeof(cmd), 0);
				if (n <= 0) {
					close(fClients[i - 1].fd);
					fClients[i - 1].fd = -1;
					continue;
				}
				if (n == sizeof(cmd) && cmd.magic == mbeipu::kMbeCamCmdMagic) {
					handleClientCmdLocked(fClients[i - 1], cmd);
				}
			}
		}
		fClients.erase(std::remove_if(fClients.begin(), fClients.end(),
		                              [](const CamClient &c) { return c.fd < 0; }),
		               fClients.end());
	}

	void handleClientCmdLocked(CamClient &c, const mbeipu::MbeCamClientCmd &cmd) {
		if (cmd.cmd == mbeipu::kMbeCamCmdStartStream) {
			c.streaming   = true;
			c.camId       = (cmd.camId <= 1u) ? cmd.camId : 0u;
			c.outWidth    = (cmd.outWidth == 1920u) ? 1920u : 1280u;
			c.outHeight   = (cmd.outWidth == 1920u) ? 1080u : 720u;
			if (cmd.vcmPos <= 1023u) c.vcmPos = cmd.vcmPos;
			c.flags       = cmd.flags;
			c.manualExp   = cmd.manualExp;
			c.activateSeq = ++fActivateSeq;
			if (c.camId == mbeipu::kMbeIpuCamRear && (cmd.flags & mbeipu::kMbeCamFlagAutoFocus) != 0u) {
				fAfTriggerSeq.fetch_add(1u);
			}
			fprintf(stderr, "[CAMD] Client fd=%d START cam=%u %ux%u vcm=%u\n",
			        c.fd, c.camId, c.outWidth, c.outHeight, c.vcmPos);
		} else if (cmd.cmd == mbeipu::kMbeCamCmdStopStream) {
			c.streaming = false;
			fprintf(stderr, "[CAMD] Client fd=%d STOP\n", c.fd);
		} else if (cmd.cmd == mbeipu::kMbeCamCmdSetControls) {
			if (cmd.vcmPos <= 1023u) {
				c.vcmPos = cmd.vcmPos;
				std::lock_guard<std::mutex> lk(fVcmMtx);
				fManualVcm.store(cmd.vcmPos);
				fDesiredVcm.store(cmd.vcmPos);
				fVcmDirty.store(true);
				fManualSeq.fetch_add(1u);
			} else if ((cmd.flags & mbeipu::kMbeCamFlagAutoFocus) != 0u) {
				fAfTriggerSeq.fetch_add(1u);
			}
		}
	}

	void closeAllClients() {
		std::lock_guard<std::mutex> lk(fClientsMtx);
		for (auto &c : fClients) {
			if (c.fd >= 0) close(c.fd);
		}
		fClients.clear();
	}

	static void *captureThreadThunk(void *arg) {
		static_cast<CamDaemon *>(arg)->captureLoop();
		return nullptr;
	}

	void applyAfVcm(uint32_t pos) {
		std::lock_guard<std::mutex> lk(fVcmMtx);
		fDesiredVcm.store(pos);
		fVcmDirty.store(true);
	}

	bool consumeVcmDirty(uint32_t *out) {
		std::lock_guard<std::mutex> lk(fVcmMtx);
		if (!fVcmDirty.exchange(false)) return false;
		*out = fDesiredVcm.load();
		return true;
	}

	void resetAeAwb(uint32_t camId) {
		const SensorProfile &prof = sensorProfileFor(camId);
		fCurExp   = prof.initExp;
		fCurGain  = prof.initGain;
		fMaxExp   = prof.maxExp;
		fMinExp   = prof.minExp;
		fMinGain  = prof.minGain;
		fMaxGain  = prof.maxGain;
		fGainR    = prof.initGainR;
		fGainB    = prof.initGainB;
		fAeCounter = 0;
		// Reset AE gain-step hysteresis state
		fAePendingGainIdx = -1;
		fAeGainHold       = 0;
		fprintf(stderr, "[CAMD] AE/AWB profile for cam=%u: %s (PROVISIONAL baseline) "
		        "targetLuma=%.1f deadband=+-%.0f%% clipFrac=%.2f initR=%.2f initB=%.2f\n",
		        camId, prof.name, prof.aeTargetLuma, prof.aeDeadband * 100.0f,
		        prof.aeClipFrac, prof.initGainR, prof.initGainB);
	}

	void updateAeAwb(uint32_t camId, const IspStatsCpu &st) {
		const SensorProfile &prof = sensorProfileFor(camId);

		// 1. AWB: prefer neutral/low-saturation pixel means, fall back to gray-world when too few
		fAwbUsingNeutral = (st.cntNeutralR >= prof.awbMinNeutralSamples &&
		                    st.cntNeutralG >= prof.awbMinNeutralSamples &&
		                    st.cntNeutralB >= prof.awbMinNeutralSamples);
		uint32_t aSumR = fAwbUsingNeutral ? st.sumNeutralR : st.sumR;
		uint32_t aSumG = fAwbUsingNeutral ? st.sumNeutralG : st.sumG;
		uint32_t aSumB = fAwbUsingNeutral ? st.sumNeutralB : st.sumB;
		uint32_t aCntR = fAwbUsingNeutral ? st.cntNeutralR : st.cntR;
		uint32_t aCntG = fAwbUsingNeutral ? st.cntNeutralG : st.cntG;
		uint32_t aCntB = fAwbUsingNeutral ? st.cntNeutralB : st.cntB;
		if (aCntR > 32 && aCntG > 32 && aCntB > 32) {
			float mR = static_cast<float>(aSumR) / aCntR;
			float mG = static_cast<float>(aSumG) / aCntG;
			float mB = static_cast<float>(aSumB) / aCntB;
			if (mR > 4.0f && mG > 4.0f && mB > 4.0f) {
				float tR = clampf(mG / mR, 0.75f, 2.75f);
				float tB = clampf(mG / mB, 0.75f, 2.50f);
				// Large target-vs-current deviation => fast update; steady scene => slow smoothing
				float devR = fabsf(tR - fGainR) / (fGainR > 0.001f ? fGainR : 0.001f);
				float devB = fabsf(tB - fGainB) / (fGainB > 0.001f ? fGainB : 0.001f);
				float alpha = (devR > prof.awbFastThreshold || devB > prof.awbFastThreshold)
				              ? prof.awbFastAlpha : prof.awbSlowAlpha;
				fGainR = (1.0f - alpha) * fGainR + alpha * tR;
				fGainB = (1.0f - alpha) * fGainB + alpha * tB;
			}
		}
		if ((fAeCounter % 120u) == 0u) {
			fprintf(stderr, "[AWB] cam=%u gainR=%.3f gainB=%.3f src=%s\n",
			        camId, fGainR, fGainB, fAwbUsingNeutral ? "neutral" : "gray");
		}

		// 2. Smooth AE/AGC closed loop (update sensor every 2 frames to match 2-frame pipeline latency)
		++fAeCounter;
		if ((fAeCounter & 1u) != 0 || st.cntLuma < 64) return;

		float meanLuma = static_cast<float>(st.sumLuma) / st.cntLuma; // linear post-BLC (0..959)
		float clipFrac = static_cast<float>(st.clipCnt) / static_cast<float>(st.cntR + st.cntG + st.cntB + 1u);
		const float targetLuma = prof.aeTargetLuma;

		float ratio = 1.0f;
		if (clipFrac > prof.aeClipFrac) {
			ratio = 0.86f; // highlight protection
		} else if (meanLuma < targetLuma * (1.0f - prof.aeDeadband) ||
		           meanLuma > targetLuma * (1.0f + prof.aeDeadband)) {
			float rawRatio = targetLuma / (meanLuma > 5.0f ? meanLuma : 5.0f);
			// Damp step to prevent hunting
			ratio = clampf(1.0f + (rawRatio - 1.0f) * prof.aeDamp, prof.aeMinRatio, prof.aeMaxRatio);
		} else {
			// Inside deadband: clear any pending gain-step candidate
			fAePendingGainIdx = -1;
			fAeGainHold       = 0;
			return; // inside deadband
		}

		if (camId == mbeipu::kMbeIpuCamFront) {
			// GC5035: analog gain code 0x100..0x1000 (linear = aGain/256)
			float gMult = fCurGain / 256.0f;
			float total = fCurExp * gMult * ratio;
			if (total <= fMaxExp) {
				fCurExp  = clampf(total, fMinExp, fMaxExp);
				fCurGain = fMinGain;
			} else {
				fCurExp  = fMaxExp;
				float ng = (total / fMaxExp) * 256.0f;
				fCurGain = clampf(ng, fMinGain, fMaxGain);
			}
			fDrv.setControls(static_cast<uint32_t>(fCurExp + 0.5f),
			                 static_cast<uint32_t>(fCurGain + 0.5f),
			                 mbeipu::kMbeIpuCtrlNoChange);
		} else {
			// GC8034: analog gain index 0..6 (1.0x..7.66x)
			static const float kGainTab[7] = { 1.0f, 1.375f, 1.95f, 2.7f, 3.8f, 5.4f, 7.66f };
			int gi = static_cast<int>(fCurGain + 0.5f);
			if (gi < 0) gi = 0;
			if (gi > 6) gi = 6;
			float gMult = kGainTab[gi];
			float total = fCurExp * gMult * ratio;
			if (!prof.aeGainHysteresis) {
				// Original fallback logic: raise gain index immediately when exposure saturates;
				// the original path never lowers the index.
				if (total <= fMaxExp) {
					fCurExp  = clampf(total, fMinExp, fMaxExp);
					fCurGain = static_cast<float>(gi);
				} else {
					fCurExp  = fMaxExp;
					float need = total / fMaxExp;
					int ng = 6;
					for (int i = 0; i <= 6; ++i) {
						if (kGainTab[i] >= need) { ng = i; break; }
					}
					fCurGain = static_cast<float>(ng);
				}
			} else {
				// Exposure-first desired gain index: smallest step whose exposure fits in fMaxExp.
				int desired = 0;
				if (total > fMaxExp) {
					float need = total / fMaxExp;
					desired = 6;
					for (int i = 0; i <= 6; ++i) {
						if (kGainTab[i] >= need) { desired = i; break; }
					}
				}
				int target = gi;
				if (desired > gi) {
					target = desired;
				} else if (desired < gi) {
					// Only step down when the resulting exposure keeps headroom below maxExp
					float expAfter = total / kGainTab[desired];
					if (expAfter <= fMaxExp * prof.aeGainDownMargin) {
						target = desired;
					}
				}
				if (target != gi) {
					// Require aeGainHoldUpdates consecutive AE decisions (one every 2 frames)
					// to request the same step before actually changing the index.
					if (fAePendingGainIdx == target) {
						++fAeGainHold;
					} else {
						fAePendingGainIdx = target;
						fAeGainHold       = 1;
					}
					if (fAeGainHold >= prof.aeGainHoldUpdates) {
						gi = target;
						fAePendingGainIdx = -1;
						fAeGainHold       = 0;
					}
				} else {
					fAePendingGainIdx = -1;
					fAeGainHold       = 0;
				}
				fCurExp  = clampf(total / kGainTab[gi], fMinExp, fMaxExp);
				fCurGain = static_cast<float>(gi);
			}
			uint32_t vcmArg = mbeipu::kMbeIpuCtrlNoChange;
			uint32_t vcmReq = 0u;
			if (consumeVcmDirty(&vcmReq)) vcmArg = vcmReq;
			fDrv.setControls(static_cast<uint32_t>(fCurExp + 0.5f),
			                 static_cast<uint32_t>(fCurGain + 0.5f),
			                 vcmArg);
		}
	}

	void captureLoop() {
		uint32_t activeCam   = 0xFFFFFFFFu;
		uint32_t activeW     = 1280u;
		uint32_t activeH     = 720u;
		uint64_t activeSeq   = 0;
		uint64_t idleSinceNs = 0;
		uint32_t seq         = 0;
		uint64_t fpsWinStart = hostTimeNs();
		uint32_t fpsWinCnt   = 0;
		uint32_t curFpsX10   = 300u;
		uint32_t afSeenManualSeq  = fManualSeq.load();
		uint32_t afSeenTriggerSeq = fAfTriggerSeq.load();
		uint32_t afWarmupFrames = 0u;

		std::vector<uint8_t> nv12Buf(1920u * 1080u * 3u / 2u);

		while (gRunning.load()) {
			bool     wantStream = false;
			uint32_t wantCam    = 0;
			uint32_t wantW      = 1280;
			uint32_t wantH      = 720;
			uint32_t wantVcm    = 350;
			uint32_t wantFlags  = 0;
			uint64_t bestSeq    = 0;
			uint64_t wantSeq    = 0;
			bool     afSkipThisFrame = false;

			{
				std::lock_guard<std::mutex> lk(fClientsMtx);
				for (const auto &c : fClients) {
					if (c.streaming && c.activateSeq >= bestSeq) {
						bestSeq    = c.activateSeq;
						wantStream = true;
						wantCam    = c.camId;
						wantW      = c.outWidth;
						wantH      = c.outHeight;
						wantVcm    = c.vcmPos;
						wantFlags  = c.flags;
						wantSeq    = c.activateSeq;
					}
				}
			}

			if (!wantStream) {
				if (fDrv.isStreaming()) {
					if (idleSinceNs == 0) idleSinceNs = hostTimeNs();
					// 500 ms idle grace period so quick app camera switches don't power-cycle ISYS
					if (hostTimeNs() - idleSinceNs > 500000000ULL) {
						fDrv.stopStream(true);
						activeCam   = 0xFFFFFFFFu;
						idleSinceNs = 0;
					}
				}
				usleep(20000);
				continue;
			}
			idleSinceNs = 0;

			// Start or switch camera if needed
			if (!fDrv.isStreaming() || activeCam != wantCam) {
				const uint32_t afManualSeqAtStart = fManualSeq.load();
				const uint32_t afTriggerSeqAtStart = fAfTriggerSeq.load();
				if (fDrv.isStreaming()) {
					fDrv.stopStream(false);
				}
				if (!fDrv.openAndAuth(fFwPath.c_str())) {
					usleep(250000);
					continue;
				}
				resetAeAwb(wantCam);
				{
					std::lock_guard<std::mutex> lk(fVcmMtx);
					fDesiredVcm.store(wantVcm);
					fVcmDirty.store(false);
				}
				mbeipu::MbeIpuStreamInfoOut sinfo {};
				if (!fDrv.startStream(wantCam,
				                      static_cast<uint32_t>(fCurExp),
				                      static_cast<uint32_t>(fCurGain),
				                      wantVcm, &sinfo)) {
					usleep(250000);
					continue;
				}
				if (!fIsp.isMetal()) {
					fIsp.init();
				}
				activeCam   = wantCam;
				activeW     = wantW;
				activeH     = wantH;
				activeSeq   = wantSeq;
				fpsWinStart = hostTimeNs();
				fpsWinCnt   = 0;

				// P1-B: rear GC8034 one-shot contrast AF starts with each new stream.
				afSeenManualSeq  = afManualSeqAtStart;
				afSeenTriggerSeq = afTriggerSeqAtStart;
				if (wantCam == mbeipu::kMbeIpuCamRear) {
					fAf.reset();
					afWarmupFrames = 120u;
					afSkipThisFrame = true;
				} else {
					fAf.reset();
				}
			} else {
				activeW = wantW;
				activeH = wantH;
				if (wantSeq != activeSeq) {
					activeSeq = wantSeq;
					afSeenManualSeq  = fManualSeq.load();
					afSeenTriggerSeq = fAfTriggerSeq.load();
					if (wantCam == mbeipu::kMbeIpuCamRear) {
						fAf.reset();
						afWarmupFrames = 120u;
						afSkipThisFrame = true;
					}
				}
			}
			{
				uint32_t vcmArg = 0u;
				if (activeCam == mbeipu::kMbeIpuCamRear && consumeVcmDirty(&vcmArg)) {
					fDrv.setControls(mbeipu::kMbeIpuCtrlNoChange,
					                 mbeipu::kMbeIpuCtrlNoChange,
					                 vcmArg);
				}
			}

			// Wait for next completed triple-buffered Bayer frame (zero-copy!)
			mbeipu::MbeIpuFrameReadyOut fr {};
			if (!fDrv.waitNextFrame(100u, &fr)) {
				continue;
			}

			const auto &sinfo = fDrv.streamInfo();
			const uint8_t *slot = fDrv.slotPtr(fr.slotIndex);
			if (!slot) continue;

			// Compute centered 16:9 crop inside 4:3 sensor active area
			IspParamsCpu ip {};
			ip.srcWidth     = sinfo.width;
			ip.srcHeight    = sinfo.height;
			ip.srcStrideU16 = sinfo.stride / 2u;
			ip.bayerOrder   = sinfo.bayerOrder;
			ip.outWidth     = activeW;
			ip.outHeight    = activeH;
			ip.cropW        = static_cast<float>(sinfo.width);
			ip.cropH        = ip.cropW * (static_cast<float>(activeH) / static_cast<float>(activeW));
			if (ip.cropH > static_cast<float>(sinfo.height)) {
				ip.cropH = static_cast<float>(sinfo.height);
				ip.cropW = ip.cropH * (static_cast<float>(activeW) / static_cast<float>(activeH));
			}
			ip.cropX        = 0.5f * (static_cast<float>(sinfo.width) - ip.cropW);
			ip.cropY        = 0.5f * (static_cast<float>(sinfo.height) - ip.cropH);
			ip.blackLevel   = 64.0f;
			ip.gainR        = fGainR;
			ip.gainG        = 1.0f;
			ip.gainB        = fGainB;
			ip.digitalGain  = 1.05f;
			ip.mirrorX      = (wantFlags & 1u) ? 1u : 0u;
			// Per-sensor CCM from the profile (provisional generic matrix; replace after color-card fit)
			memcpy(ip.ccm, sensorProfileFor(activeCam).ccm, sizeof(ip.ccm));

			const uint32_t nv12Bytes = activeW * activeH * 3u / 2u;
			if (nv12Buf.size() < nv12Bytes) nv12Buf.resize(nv12Bytes);

			IspStatsCpu stats {};
			fIsp.processFrame(slot, sinfo.slotStride, ip, nv12Buf.data(), &stats);
			updateAeAwb(activeCam, stats);

			if (activeCam == mbeipu::kMbeIpuCamRear) {
				const uint64_t afNowNs = hostTimeNs();
				const uint32_t ms = fManualSeq.load();
				if (ms != afSeenManualSeq) {
					afSeenManualSeq = ms;
					if (fAf.manualOverride()) {
						fprintf(stderr, "[AF] manual override vcm=%u (auto AF stopped)\n",
						        fDesiredVcm.load());
					}
					const uint32_t manualVcm = fManualVcm.load();
					std::lock_guard<std::mutex> lk(fVcmMtx);
					fDesiredVcm.store(manualVcm);
					fVcmDirty.store(true);
				}
				bool afRestarted = false;
				const uint32_t ts = fAfTriggerSeq.load();
				if (ts != afSeenTriggerSeq) {
					afSeenTriggerSeq = ts;
					applyAfVcm(fAf.start(fDesiredVcm.load(), afNowNs, "user-trigger"));
					afRestarted = true;
				}
				if (afWarmupFrames > 0u) {
					if (--afWarmupFrames == 0u) {
						applyAfVcm(fAf.start(fDesiredVcm.load(), afNowNs, "stream-delayed"));
						afRestarted = true;
					}
				}
				if (!afSkipThisFrame && !afRestarted) {
					uint32_t afVcm = 0u;
					if (fAf.onFrame(nv12Buf.data(), activeW, activeH, activeW, afNowNs, &afVcm)) {
						applyAfVcm(afVcm);
					}
				}
			}

			++fpsWinCnt;
			const uint64_t nowNs = hostTimeNs();
			if (nowNs - fpsWinStart >= 1000000000ULL) {
				curFpsX10   = static_cast<uint32_t>((static_cast<uint64_t>(fpsWinCnt) * 10000000000ULL) / (nowNs - fpsWinStart));
				fpsWinStart = nowNs;
				fpsWinCnt   = 0;
			}

			mbeipu::MbeCamFrameHdr hdr {};
			hdr.magic       = mbeipu::kMbeCamFrameMagic;
			hdr.camId       = activeCam;
			hdr.width       = activeW;
			hdr.height      = activeH;
			hdr.strideY     = activeW;
			hdr.strideUV    = activeW;
			hdr.nv12Bytes   = nv12Bytes;
			hdr.seq         = ++seq;
			hdr.exposure    = static_cast<uint32_t>(fCurExp + 0.5f);
			hdr.gain        = static_cast<uint32_t>(fCurGain + 0.5f);
			hdr.vcmPos      = fDesiredVcm.load();
			hdr.fpsX10      = curFpsX10;
			hdr.timestampNs = nowNs;

			// Broadcast finished NV12 frame to subscribed clients matching activeCam
			std::vector<int> targets;
			{
				std::lock_guard<std::mutex> lk(fClientsMtx);
				for (const auto &c : fClients) {
					if (c.streaming && c.camId == activeCam && c.fd >= 0) {
						targets.push_back(c.fd);
					}
				}
			}
			for (int fd : targets) {
				if (!sendAll(fd, &hdr, sizeof(hdr)) || !sendAll(fd, nv12Buf.data(), nv12Bytes)) {
					// Will be cleaned up on next poll if disconnected
				}
			}
		}

		fDrv.stopStream(true);
	}

	std::string             fFwPath;
	int                     fListenFd = -1;
	SoftIspEngine           fIsp;
	KernelCamDriver         fDrv;
	std::mutex              fClientsMtx;
	std::vector<CamClient>  fClients;
	uint64_t                fActivateSeq = 0;

	// AE / AWB state
	float                   fCurExp  = 1800.0f;
	float                   fCurGain = 48.0f;
	float                   fMinExp  = 20.0f;
	float                   fMaxExp  = 2510.0f;
	float                   fMinGain = 0.0f;
	float                   fMaxGain = 220.0f;
	float                   fGainR   = 1.65f;
	float                   fGainB   = 1.35f;
	uint32_t                fAeCounter = 0;
	int                     fAePendingGainIdx = -1;
	uint32_t                fAeGainHold = 0;
	bool                    fAwbUsingNeutral = false;
	std::atomic<uint32_t>   fDesiredVcm{350};
	std::atomic<bool>       fVcmDirty{false};
	std::atomic<uint32_t>   fManualVcm{350};
	// P1-B: rear GC8034 contrast AF state (capture thread only) and its mailbox.
	ContrastAf              fAf;
	std::mutex              fVcmMtx;
	std::atomic<uint32_t>   fManualSeq{0};
	std::atomic<uint32_t>   fAfTriggerSeq{0};
};

} // namespace

int main(int argc, char **argv) {
	signal(SIGINT,  onSignal);
	signal(SIGTERM, onSignal);
	signal(SIGPIPE, SIG_IGN);

	const char *fwPath = mbeipu::kMbeCamFwPath;
	for (int i = 1; i < argc; ++i) {
		if (strcmp(argv[i], "--fw") == 0 && i + 1 < argc) {
			fwPath = argv[++i];
		}
	}
	if (access(fwPath, R_OK) != 0 && access("ipu6epadln_fw.bin", R_OK) == 0) {
		fwPath = "ipu6epadln_fw.bin";
	}

	CamDaemon daemon;
	return daemon.run(fwPath);
}
