/*
* Copyright (C) 2025 Visual Computing Research Center, Shenzhen University
 *
 * This program is free software: you can redistribute it and/or modify
 * it under the terms of the GNU Affero General Public License as published
 * by the Free Software Foundation, either version 3 of the License, or
 * (at your option) any later version.
 *
 * This program is distributed in the hope that it will be useful,
 * but WITHOUT ANY WARRANTY; without even the implied warranty of
 * MERCHANTABILITY or FITNESS FOR A PARTICULAR PURPOSE.  See the
 * GNU Affero General Public License for more details.
 *
 * You should have received a copy of the GNU Affero General Public License
 * along with this program.  If not, see <https://www.gnu.org/licenses/>.
*/

#pragma once

#include "CoreMinimal.h"
#include "Async/Async.h"
#include "Components/SceneComponent.h"
#include "Components/SceneCaptureComponent2D.h"
#include "Containers/Ticker.h"
#include "DataStructures/RecordData.h"
#include "SensorBase.generated.h"


enum class ESensorType : uint8
{
	Lidar = 3,
	RGBCamera = 4,
	DepthCamera = 5,
	NormalCamera = 6,
	SegmentationCamera = 7,
	BaseColorCamera = 8,
	MaterialPropertiesCamera = 9,
	RGBLinearCamera = 10,
	BaseColorLinearCamera = 11,
	ShadingCamera = 12
};

namespace SensorDefaults
{
	constexpr float RecordInterval = 0.2f;
}

class VCCSIM_API FSensorConfig
{
public:
	float RecordInterval = SensorDefaults::RecordInterval;
};

struct VCCSIM_API FVCCSimOdom
{
	FVector Location = FVector::ZeroVector;
	FRotator Rotation = FRotator::ZeroRotator;
	FVector LinearVelocity = FVector::ZeroVector;
	FVector AngularVelocity = FVector::ZeroVector;
};

namespace CameraDefaults
{
	constexpr float FOV = 90.0f;
	constexpr int32 Width = 512;
	constexpr int32 Height = 512;
}

class VCCSIM_API FCameraConfig : public FSensorConfig
{
public:
	float FOV = CameraDefaults::FOV;
	int32 Width = CameraDefaults::Width;
	int32 Height = CameraDefaults::Height;
};

struct VCCSIM_API FSensorDataPacket
{
	ESensorType Type;
	int32 SensorIndex;
	AActor* OwnerActor;
	FString OwnerActorName;
	TSharedPtr<FSensorData> Data;
	bool bValid;

	FSensorDataPacket()
		: Type(ESensorType::RGBCamera)
		, SensorIndex(0)
		, OwnerActor(nullptr)
		, Data(nullptr)
		, bValid(false)
	{
	}
};

UCLASS(Abstract, ClassGroup = (VCCSIM), meta = (BlueprintSpawnableComponent))
class VCCSIM_API USensorBaseComponent : public USceneComponent
{
	GENERATED_BODY()

public:
	USensorBaseComponent();

	virtual ESensorType GetSensorType() const PURE_VIRTUAL(
		USensorBaseComponent::GetSensorType, return ESensorType::RGBCamera;);

	UFUNCTION(BlueprintCallable, Category = "Sensor")
	virtual void SetRecordState(bool RState) { RecordState = RState; }

	virtual void Configure(const FSensorConfig& Config){};

	UFUNCTION(BlueprintCallable, Category = "Sensor")
	virtual bool IsConfigured() const { return bBPConfigured; }

	UFUNCTION(BlueprintCallable, Category = "Sensor")
	virtual int32 GetSensorIndex() const { return SensorIndex; }

	UFUNCTION(BlueprintCallable, Category = "Sensor")
	virtual float GetRecordInterval() const { return RecordInterval; }

protected:
	virtual void BeginPlay() override;
	virtual void OnComponentCreated() override;

public:
	// If the sensor has been configured via Editor or BP
	// If true, cpp HUD will not override the configuration
	UPROPERTY(EditAnywhere, BlueprintReadWrite, Category = "Sensor|Config")
	bool bBPConfigured = false;

	// This index is assgined in BP or Editor to identify multiple sensors of the same type
	UPROPERTY(EditAnywhere, BlueprintReadWrite, Category = "Sensor|Config")
	int32 SensorIndex = 0;

protected:
	bool RecordState = false;
	float RecordInterval = SensorDefaults::RecordInterval;
};

UCLASS(Abstract, ClassGroup = (VCCSIM), meta = (BlueprintSpawnableComponent))
class VCCSIM_API UCameraBaseComponent : public USensorBaseComponent
{
	GENERATED_BODY()

public:
	UCameraBaseComponent();
	virtual ~UCameraBaseComponent();

	virtual void InitializeRenderTargets() PURE_VIRTUAL(UCameraBaseComponent::InitializeRenderTargets);
	virtual void SetCaptureComponent() const;
	virtual std::pair<int32, int32> GetImageSize() const { return {Width, Height}; }
	virtual void Configure(const FSensorConfig& Config) override {};

	void WarmupCapture();
	void ComputeIntrinsics();

	/** Poll this camera's in-flight async GPU readbacks and deliver any the GPU has
	 *  finished. Driven automatically by a self-managed per-frame ticker. */
	void PollReadbacks();
	FMatrix44f GetCameraIntrinsics() const { return CameraIntrinsics; }
	double GetLastCaptureTimestamp() const { return LastCaptureTimestamp; }

	virtual UTextureRenderTarget2D* GetRenderTarget() const PURE_VIRTUAL(UCameraBaseComponent::GetRenderTarget, return nullptr;);
	virtual FIntPoint GetResolution() const { return FIntPoint(Width, Height); }

	/** True for channels where 2x2 supersampling + box downsampling is valid (BaseColor, BaseColorLinear,
	 *  RGBLinear, MaterialProperties, Normal). False for Depth / Segmentation where edge blending is invalid. */
	virtual bool SupportsSSAA() const { return false; }

	/** Effective supersampling scale: 2 when SupportsSSAA() && bEnableSSAA, otherwise 1. */
	int32 GetSSAAFactor() const { return (SupportsSSAA() && bEnableSSAA) ? 2 : 1; }

	/** Internal RenderTarget pixel dimensions (Width*SSAA x Height*SSAA). */
	FIntPoint GetRenderTargetSize() const
	{
		const int32 S = GetSSAAFactor();
		return FIntPoint(Width * S, Height * S);
	}

	/** Update Width/Height, recompute intrinsics, and re-initialize RenderTarget if already allocated. */
	void SetResolution(int32 NewWidth, int32 NewHeight);

	/** Toggle 2x2 SSAA on this camera and re-initialize RenderTarget if already allocated. */
	void SetEnableSSAA(bool bEnable);

	/** Copy (SSAA==1) or 2x2 linear-space box-downsample (SSAA==2) an sRGB FColor readback buffer. */
	static void CopyOrDownsampleColorSRGB(
		const void* Mapped, int32 RowPitchInPixels, int32 OutW, int32 OutH, int32 SSAA, TArray<FColor>& OutData);

	/** Copy (SSAA==1) or 2x2 linear box-downsample (SSAA==2) a linear RGBA16F readback buffer. */
	static void CopyOrDownsampleFloat16Linear(
		const void* Mapped, int32 RowPitchInPixels, int32 OutW, int32 OutH, int32 SSAA, TArray<FFloat16Color>& OutData);

	/** Copy (SSAA==1) or 2x2 sky-aware re-normalizing downsample (SSAA==2) a world-normal [-1,1] RGBA16F buffer. */
	static void CopyOrDownsampleNormalFloat16(
		const void* Mapped, int32 RowPitchInPixels, int32 OutW, int32 OutH, int32 SSAA, TArray<FFloat16Color>& OutData);

	/** Copy a 1-spp R32F depth readback buffer row-by-row (respecting GPU row pitch). */
	static void CopyFloat32(
		const void* Mapped, int32 RowPitchInPixels, int32 OutW, int32 OutH, TArray<float>& OutData);

protected:
	bool CheckComponentAndRenderTarget() const;

	/** Execute Work immediately when already on the GameThread, otherwise marshal safely via TWeakObjectPtr. */
	template<typename TCamera, typename TWorkFn>
	static void RunOnGameThread(
		TCamera* Self,
		TWorkFn&& Work,
		TUniqueFunction<void()> OnExpired = nullptr)
	{
		if (IsInGameThread())
		{
			if (IsValid(Self)) Work(Self);
			else if (OnExpired) OnExpired();
			return;
		}
		TWeakObjectPtr<TCamera> WeakSelf(Self);
		AsyncTask(ENamedThreads::GameThread,
			[WeakSelf, Work = Forward<TWorkFn>(Work), OnExpired = MoveTemp(OnExpired)]() mutable
			{
				if (TCamera* Strong = WeakSelf.Get()) Work(Strong);
				else if (OnExpired) OnExpired();
			});
	}

	/** Enqueue a non-blocking GPU readback of RenderTarget. Once the GPU finishes the copy,
	 *  a later PollReadbacks() locks the staging buffer and calls OnReady(MappedData,
	 *  RowPitchInPixels) on the render thread. On failure/teardown, OnReady(nullptr, 0) is
	 *  guaranteed to be invoked so callers never deadlock waiting for completion. */
	void EnqueueReadback(TUniqueFunction<void(const void* MappedData, int32 RowPitchInPixels)> OnReady);

public:
	UPROPERTY(EditAnywhere, BlueprintReadWrite, Category = "Camera|Config")
	float FOV = CameraDefaults::FOV;
	UPROPERTY(EditAnywhere, BlueprintReadWrite, Category = "Camera|Config")
	int32 Width = CameraDefaults::Width;
	UPROPERTY(EditAnywhere, BlueprintReadWrite, Category = "Camera|Config")
	int32 Height = CameraDefaults::Height;

	/** Enable 2x2 supersampling (SSAA) for supported G-Buffer / SceneCapture cameras (renders at 2W x 2H
	 *  and box-downsamples to Width x Height). Ignored on Depth / Segmentation cameras. */
	UPROPERTY(EditAnywhere, BlueprintReadWrite, Category = "Camera|Config")
	bool bEnableSSAA = true;

protected:
	UPROPERTY()
	USceneCaptureComponent2D* CaptureComponent = nullptr;
	UPROPERTY()
	UTextureRenderTarget2D* RenderTarget = nullptr;

	FMatrix44f CameraIntrinsics;
	double LastCaptureTimestamp = 0.0;

private:
	void EnsurePollTicker();

	struct FReadbackState;
	TSharedPtr<FReadbackState, ESPMode::ThreadSafe> ReadbackState;
	FTSTicker::FDelegateHandle PollTickerHandle;
};