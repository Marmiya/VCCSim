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

DEFINE_LOG_CATEGORY_STATIC(LogCameraSensor, Log, All);


#include "Sensors/SensorBase.h"
#include "Engine/World.h"
#include "Engine/TextureRenderTarget2D.h"
#include "GameFramework/Actor.h"
#include "RenderingThread.h"
#include "RHIGPUReadback.h"
#include <atomic>

USensorBaseComponent::USensorBaseComponent()
{
	PrimaryComponentTick.bCanEverTick = true;
	PrimaryComponentTick.bStartWithTickEnabled = true;
}

void USensorBaseComponent::BeginPlay()
{
	Super::BeginPlay();
	SetComponentTickEnabled(false);
}

void USensorBaseComponent::OnComponentCreated()
{
	Super::OnComponentCreated();
}

UCameraBaseComponent::UCameraBaseComponent()
{
	CaptureComponent = CreateDefaultSubobject<USceneCaptureComponent2D>(TEXT("CaptureComponent"));
	if (CaptureComponent)
	{
		CaptureComponent->SetupAttachment(this);
		CaptureComponent->PrimitiveRenderMode = ESceneCapturePrimitiveRenderMode::PRM_RenderScenePrimitives;
		CaptureComponent->bCaptureEveryFrame = false;
		CaptureComponent->bCaptureOnMovement = false;
	}
	else 
	{
		UE_LOG(LogCameraSensor, Error, TEXT("Failed to create CaptureComponent!"));
	}
	ComputeIntrinsics();
}

void UCameraBaseComponent::SetCaptureComponent() const
{
	if (!CaptureComponent) return;

	CaptureComponent->FOVAngle = FOV;
	CaptureComponent->ProjectionType = ECameraProjectionMode::Perspective;

	if (RenderTarget)
	{
		CaptureComponent->TextureTarget = RenderTarget;
	}
	else 
	{
		UE_LOG(LogCameraSensor, Error, TEXT("GetRenderTarget() returned null!"));
	}
}

bool UCameraBaseComponent::CheckComponentAndRenderTarget() const
{
	const FIntPoint RTSize = GetRenderTargetSize();
	return CaptureComponent && RenderTarget
		&& RenderTarget->SizeX == RTSize.X
		&& RenderTarget->SizeY == RTSize.Y;
}

void UCameraBaseComponent::SetResolution(int32 NewWidth, int32 NewHeight)
{
	NewWidth = FMath::Max(NewWidth, 1);
	NewHeight = FMath::Max(NewHeight, 1);
	Width = NewWidth;
	Height = NewHeight;
	ComputeIntrinsics();
	if (RenderTarget)
	{
		const FIntPoint RTSize = GetRenderTargetSize();
		if (RenderTarget->SizeX != RTSize.X || RenderTarget->SizeY != RTSize.Y)
		{
			InitializeRenderTargets();
			SetCaptureComponent();
		}
	}
}

void UCameraBaseComponent::SetEnableSSAA(bool bEnable)
{
	bEnableSSAA = bEnable;
	if (RenderTarget)
	{
		const FIntPoint RTSize = GetRenderTargetSize();
		if (RenderTarget->SizeX != RTSize.X || RenderTarget->SizeY != RTSize.Y)
		{
			InitializeRenderTargets();
			SetCaptureComponent();
		}
	}
}

void UCameraBaseComponent::CopyOrDownsampleColorSRGB(
	const void* Mapped, int32 RowPitchInPixels, int32 OutW, int32 OutH, int32 SSAA, TArray<FColor>& OutData)
{
	if (!Mapped || OutW <= 0 || OutH <= 0)
	{
		OutData.Reset();
		return;
	}
	OutData.SetNumUninitialized(OutW * OutH);
	if (SSAA <= 1)
	{
		const uint8* Src = static_cast<const uint8*>(Mapped);
		uint8* Dst = reinterpret_cast<uint8*>(OutData.GetData());
		const int32 SrcRowBytes = RowPitchInPixels * sizeof(FColor);
		const int32 DstRowBytes = OutW * sizeof(FColor);
		for (int32 Row = 0; Row < OutH; ++Row)
		{
			FMemory::Memcpy(Dst + Row * DstRowBytes, Src + Row * SrcRowBytes, DstRowBytes);
		}
		return;
	}

	const FColor* SrcPixels = static_cast<const FColor*>(Mapped);
	FColor* DstPixels = OutData.GetData();
	for (int32 y = 0; y < OutH; ++y)
	{
		const FColor* Row0 = SrcPixels + (y * 2) * RowPitchInPixels;
		const FColor* Row1 = SrcPixels + (y * 2 + 1) * RowPitchInPixels;
		FColor* DstRow = DstPixels + y * OutW;
		for (int32 x = 0; x < OutW; ++x)
		{
			const int32 sx = x * 2;
			// Average in linear light space (via UE's sRGB LUT) so high-contrast edges do not darken.
			const FLinearColor L00(Row0[sx]);
			const FLinearColor L10(Row0[sx + 1]);
			const FLinearColor L01(Row1[sx]);
			const FLinearColor L11(Row1[sx + 1]);
			const FLinearColor Avg = (L00 + L10 + L01 + L11) * 0.25f;
			DstRow[x] = Avg.ToFColor(/*bSRGB=*/true);
		}
	}
}

void UCameraBaseComponent::CopyOrDownsampleFloat16Linear(
	const void* Mapped, int32 RowPitchInPixels, int32 OutW, int32 OutH, int32 SSAA, TArray<FFloat16Color>& OutData)
{
	if (!Mapped || OutW <= 0 || OutH <= 0)
	{
		OutData.Reset();
		return;
	}
	OutData.SetNumUninitialized(OutW * OutH);
	if (SSAA <= 1)
	{
		const uint8* Src = static_cast<const uint8*>(Mapped);
		uint8* Dst = reinterpret_cast<uint8*>(OutData.GetData());
		const int32 SrcRowBytes = RowPitchInPixels * sizeof(FFloat16Color);
		const int32 DstRowBytes = OutW * sizeof(FFloat16Color);
		for (int32 Row = 0; Row < OutH; ++Row)
		{
			FMemory::Memcpy(Dst + Row * DstRowBytes, Src + Row * SrcRowBytes, DstRowBytes);
		}
		return;
	}

	const FFloat16Color* SrcPixels = static_cast<const FFloat16Color*>(Mapped);
	FFloat16Color* DstPixels = OutData.GetData();
	for (int32 y = 0; y < OutH; ++y)
	{
		const FFloat16Color* Row0 = SrcPixels + (y * 2) * RowPitchInPixels;
		const FFloat16Color* Row1 = SrcPixels + (y * 2 + 1) * RowPitchInPixels;
		FFloat16Color* DstRow = DstPixels + y * OutW;
		for (int32 x = 0; x < OutW; ++x)
		{
			const int32 sx = x * 2;
			const FFloat16Color& C00 = Row0[sx];
			const FFloat16Color& C10 = Row0[sx + 1];
			const FFloat16Color& C01 = Row1[sx];
			const FFloat16Color& C11 = Row1[sx + 1];

			FFloat16Color Out;
			Out.R = FFloat16(0.25f * (C00.R.GetFloat() + C10.R.GetFloat() + C01.R.GetFloat() + C11.R.GetFloat()));
			Out.G = FFloat16(0.25f * (C00.G.GetFloat() + C10.G.GetFloat() + C01.G.GetFloat() + C11.G.GetFloat()));
			Out.B = FFloat16(0.25f * (C00.B.GetFloat() + C10.B.GetFloat() + C01.B.GetFloat() + C11.B.GetFloat()));
			Out.A = FFloat16(0.25f * (C00.A.GetFloat() + C10.A.GetFloat() + C01.A.GetFloat() + C11.A.GetFloat()));
			DstRow[x] = Out;
		}
	}
}

void UCameraBaseComponent::CopyOrDownsampleNormalFloat16(
	const void* Mapped, int32 RowPitchInPixels, int32 OutW, int32 OutH, int32 SSAA, TArray<FFloat16Color>& OutData)
{
	if (!Mapped || OutW <= 0 || OutH <= 0)
	{
		OutData.Reset();
		return;
	}
	OutData.SetNumUninitialized(OutW * OutH);
	if (SSAA <= 1)
	{
		const uint8* Src = static_cast<const uint8*>(Mapped);
		uint8* Dst = reinterpret_cast<uint8*>(OutData.GetData());
		const int32 SrcRowBytes = RowPitchInPixels * sizeof(FFloat16Color);
		const int32 DstRowBytes = OutW * sizeof(FFloat16Color);
		for (int32 Row = 0; Row < OutH; ++Row)
		{
			FMemory::Memcpy(Dst + Row * DstRowBytes, Src + Row * SrcRowBytes, DstRowBytes);
		}
		return;
	}

	const FFloat16Color* SrcPixels = static_cast<const FFloat16Color*>(Mapped);
	FFloat16Color* DstPixels = OutData.GetData();
	for (int32 y = 0; y < OutH; ++y)
	{
		const FFloat16Color* Row0 = SrcPixels + (y * 2) * RowPitchInPixels;
		const FFloat16Color* Row1 = SrcPixels + (y * 2 + 1) * RowPitchInPixels;
		FFloat16Color* DstRow = DstPixels + y * OutW;
		for (int32 x = 0; x < OutW; ++x)
		{
			const int32 sx = x * 2;
			const FFloat16Color* Samples[4] = { &Row0[sx], &Row0[sx + 1], &Row1[sx], &Row1[sx + 1] };

			FVector3f Sum(0.f, 0.f, 0.f);
			FVector3f FirstValid(0.f, 0.f, 0.f);
			float AlphaSum = 0.f;
			int32 ValidCount = 0;
			for (int32 k = 0; k < 4; ++k)
			{
				const FVector3f N(Samples[k]->R.GetFloat(), Samples[k]->G.GetFloat(), Samples[k]->B.GetFloat());
				AlphaSum += Samples[k]->A.GetFloat();
				// Sky / empty background is (0,0,0); valid world normals have ||n|| ~= 1.
				if (N.SizeSquared() > 0.25f)
				{
					if (ValidCount == 0) FirstValid = N;
					Sum += N;
					++ValidCount;
				}
			}

			FFloat16Color Out;
			if (ValidCount >= 2)
			{
				FVector3f Norm = Sum.GetSafeNormal();
				if (Norm.IsNearlyZero())
				{
					Norm = FirstValid.GetSafeNormal();
				}
				Out.R = FFloat16(Norm.X);
				Out.G = FFloat16(Norm.Y);
				Out.B = FFloat16(Norm.Z);
			}
			else
			{
				Out.R = FFloat16(0.f);
				Out.G = FFloat16(0.f);
				Out.B = FFloat16(0.f);
			}
			Out.A = FFloat16(AlphaSum * 0.25f);
			DstRow[x] = Out;
		}
	}
}

void UCameraBaseComponent::CopyFloat32(
	const void* Mapped, int32 RowPitchInPixels, int32 OutW, int32 OutH, TArray<float>& OutData)
{
	if (!Mapped || OutW <= 0 || OutH <= 0)
	{
		OutData.Reset();
		return;
	}
	OutData.SetNumUninitialized(OutW * OutH);
	const float* Src = static_cast<const float*>(Mapped);
	float* Dst = OutData.GetData();
	for (int32 Row = 0; Row < OutH; ++Row)
	{
		FMemory::Memcpy(Dst + Row * OutW, Src + Row * RowPitchInPixels, OutW * sizeof(float));
	}
}

void UCameraBaseComponent::WarmupCapture()
{
	// Warm-up runs every tick of the per-pose warm-up loop, for every camera. InitializeRenderTargets()
	// allocates a brand-new UTextureRenderTarget2D each call (it does not reuse the existing one), so
	// calling it unconditionally here leaked one full-resolution render target per warm-up frame per
	// camera — thousands over a dataset capture — until GC caught up, which it cannot during a tight
	// capture loop (OOM crash). The render target only needs creating once; resolution changes re-init
	// it through the cameras' own paths. So allocate only when it is actually missing.
	if (!CheckComponentAndRenderTarget())
	{
		InitializeRenderTargets();
	}
	SetCaptureComponent();
	if (CaptureComponent)
	{
		CaptureComponent->CaptureScene();
	}
}

void UCameraBaseComponent::ComputeIntrinsics()
{
	const float ClampedFOV = FMath::Clamp(FOV, 1.0f, 179.0f);
	const float HalfFOVRad = FMath::DegreesToRadians(ClampedFOV * 0.5f);
	// UE USceneCaptureComponent2D::FOVAngle is horizontal FOV with square pixels (fx == fy).
	const float FocalLength = Width / (2.0f * FMath::Tan(HalfFOVRad));
	const float CenterX = Width * 0.5f;
	const float CenterY = Height * 0.5f;

	CameraIntrinsics = FMatrix44f(
		FPlane4f(FocalLength, 0.0f, CenterX, 0.0f),
		FPlane4f(0.0f, FocalLength, CenterY, 0.0f),
		FPlane4f(0.0f, 0.0f, 1.0f, 0.0f),
		FPlane4f(0.0f, 0.0f, 0.0f, 1.0f)
	);
}

// ============================================================================
// Async GPU readback: non-blocking EnqueueCopy + polled Lock, so dataset capture
// never stalls the render thread on BlockUntilGPUIdle. The pending list is touched
// only inside render commands (serialized), so no extra locking is needed.
// ============================================================================

struct UCameraBaseComponent::FReadbackState
{
	struct FEntry
	{
		TUniquePtr<FRHIGPUTextureReadback> Readback;
		TUniqueFunction<void(const void*, int32)> OnReady;
	};
	TArray<FEntry> Pending;            // render-thread only
	std::atomic<int32> InFlight{ 0 };  // ++ on the game thread, -- on the render thread
};

UCameraBaseComponent::~UCameraBaseComponent()
{
	if (PollTickerHandle.IsValid())
	{
		FTSTicker::GetCoreTicker().RemoveTicker(PollTickerHandle);
		PollTickerHandle.Reset();
	}

	// Drain any pending readbacks so callers waiting on completion callbacks never deadlock
	// if this component is destroyed mid-capture.
	if (ReadbackState.IsValid() && ReadbackState->InFlight.load() > 0)
	{
		TSharedPtr<FReadbackState, ESPMode::ThreadSafe> State = ReadbackState;
		ENQUEUE_RENDER_COMMAND(VCCSimDrainReadbacksOnDestroy)(
			[State](FRHICommandListImmediate& RHICmdList)
			{
				for (FReadbackState::FEntry& Entry : State->Pending)
				{
					if (Entry.OnReady)
					{
						Entry.OnReady(nullptr, 0);
					}
					State->InFlight.fetch_sub(1);
				}
				State->Pending.Reset();
			});
	}
}

void UCameraBaseComponent::EnqueueReadback(
	TUniqueFunction<void(const void* MappedData, int32 RowPitchInPixels)> OnReady)
{
	FTextureRenderTargetResource* RTRes = RenderTarget
		? RenderTarget->GameThread_GetRenderTargetResource()
		: nullptr;
	if (!RTRes)
	{
		if (OnReady)
		{
			OnReady(nullptr, 0);
		}
		return;
	}
	if (!ReadbackState.IsValid())
	{
		ReadbackState = MakeShared<FReadbackState, ESPMode::ThreadSafe>();
	}
	ReadbackState->InFlight.fetch_add(1);

	TSharedPtr<FReadbackState, ESPMode::ThreadSafe> State = ReadbackState;
	ENQUEUE_RENDER_COMMAND(VCCSimEnqueueReadback)(
		[RTRes, State, OnReady = MoveTemp(OnReady)](FRHICommandListImmediate& RHICmdList) mutable
		{
			FRHITexture* Tex = RTRes->GetRenderTargetTexture();
			if (!Tex)
			{
				State->InFlight.fetch_sub(1);
				if (OnReady)
				{
					OnReady(nullptr, 0);
				}
				return;
			}
			FReadbackState::FEntry Entry;
			Entry.Readback = MakeUnique<FRHIGPUTextureReadback>(TEXT("VCCSimReadback"));
			Entry.Readback->EnqueueCopy(RHICmdList, Tex);
			Entry.OnReady = MoveTemp(OnReady);
			State->Pending.Add(MoveTemp(Entry));
		});

	EnsurePollTicker();
}

void UCameraBaseComponent::EnsurePollTicker()
{
	if (PollTickerHandle.IsValid())
	{
		return;
	}
	TWeakObjectPtr<UCameraBaseComponent> WeakThis(this);
	PollTickerHandle = FTSTicker::GetCoreTicker().AddTicker(
		FTickerDelegate::CreateLambda([WeakThis](float) -> bool
		{
			UCameraBaseComponent* Self = WeakThis.Get();
			if (!Self)
			{
				return false;
			}
			Self->PollReadbacks();
			if (Self->ReadbackState.IsValid() && Self->ReadbackState->InFlight.load() > 0)
			{
				return true;
			}
			Self->PollTickerHandle.Reset();
			return false;
		}), 0.0f);
}

void UCameraBaseComponent::PollReadbacks()
{
	if (!ReadbackState.IsValid())
	{
		return;
	}
	TSharedPtr<FReadbackState, ESPMode::ThreadSafe> State = ReadbackState;
	ENQUEUE_RENDER_COMMAND(VCCSimPollReadbacks)(
		[State](FRHICommandListImmediate& RHICmdList)
		{
			for (int32 i = 0; i < State->Pending.Num(); )
			{
				FReadbackState::FEntry& Entry = State->Pending[i];
				if (Entry.Readback->IsReady())
				{
					int32 RowPitchInPixels = 0;
					void* Mapped = Entry.Readback->Lock(RowPitchInPixels);
					if (Entry.OnReady)
					{
						Entry.OnReady(Mapped, RowPitchInPixels);
					}
					if (Mapped)
					{
						Entry.Readback->Unlock();
					}
					State->Pending.RemoveAtSwap(i);
					State->InFlight.fetch_sub(1);
				}
				else
				{
					++i;
				}
			}
		});
}