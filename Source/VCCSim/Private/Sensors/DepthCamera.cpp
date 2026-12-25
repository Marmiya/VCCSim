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

DEFINE_LOG_CATEGORY_STATIC(LogDepthCamera, Log, All);

#include "Sensors/DepthCamera.h"
#include "RenderingThread.h"
#include "Async/AsyncWork.h"
#include "Windows/WindowsHWrapper.h"
#include "RHI.h"


void UDepthCameraComponent::Configure(const FSensorConfig& Config)
{
    if (!bBPConfigured)
    {
        const auto DepthConfig = static_cast<const FDepthCameraConfig&>(Config);
        FOV = DepthConfig.FOV;
        Width = DepthConfig.Width;
        Height = DepthConfig.Height;
        MaxRange = DepthConfig.MaxRange;
        MinRange = DepthConfig.MinRange;
    }

    RecordInterval = Config.RecordInterval;

    ComputeIntrinsics();
    InitializeRenderTargets();
    SetCaptureComponent();
}

void UDepthCameraComponent::SetCaptureComponent() const
{
    Super::SetCaptureComponent();
    
    CaptureComponent->CaptureSource = SCS_SceneDepth;
    CaptureComponent->bAlwaysPersistRenderingState = true;
    
    CaptureComponent->ShowFlags.DisableFeaturesForUnlit();
    CaptureComponent->ShowFlags.SetAntiAliasing(false);
    CaptureComponent->ShowFlags.SetMotionBlur(false);
}

void UDepthCameraComponent::InitializeRenderTargets()
{
    RenderTarget = NewObject<UTextureRenderTarget2D>(this);
    RenderTarget->bAutoGenerateMips = false;
    RenderTarget->RenderTargetFormat = RTF_R32f;
    RenderTarget->InitCustomFormat(Width, Height, PF_R32_FLOAT, true);
}

void UDepthCameraComponent::CaptureDepthScene()
{
    RunOnGameThread(this, [](UDepthCameraComponent* Self)
    {
        if (!Self->CheckComponentAndRenderTarget())
        {
            UE_LOG(LogDepthCamera, Error,
                TEXT("Component or RenderTarget not valid! Try to initialize them."));
            Self->InitializeRenderTargets();
            Self->SetCaptureComponent();
        }
        if (Self->CaptureComponent)
        {
            Self->CaptureComponent->CaptureSceneDeferred();
        }
    });
}

void UDepthCameraComponent::CaptureDepthSceneAndProcess()
{
    AsyncGetPointCloudData([]() {});
}

void UDepthCameraComponent::AsyncGetDepthImageData(
    TFunction<void(const TArray<float>&)> Callback)
{
    auto SharedCallback = MakeShared<TFunction<void(const TArray<float>&)>>(MoveTemp(Callback));
    RunOnGameThread(this,
        [SharedCallback](UDepthCameraComponent* Self)
        {
            if (!Self->CheckComponentAndRenderTarget())
            {
                UE_LOG(LogDepthCamera, Warning,
                    TEXT("Component or RenderTarget not valid! Try to initialize them."));
                Self->InitializeRenderTargets();
                Self->SetCaptureComponent();
            }

            if (!Self->CaptureComponent)
            {
                if (SharedCallback->IsSet()) (*SharedCallback)(TArray<float>());
                return;
            }

            Self->CaptureComponent->CaptureScene();

            const int32 W = Self->Width;
            const int32 H = Self->Height;
            Self->EnqueueReadback(
                [W, H, SharedCallback](const void* Mapped, int32 RowPitchInPixels)
                {
                    TArray<float> Data;
                    UCameraBaseComponent::CopyFloat32(Mapped, RowPitchInPixels, W, H, Data);
                    if (SharedCallback->IsSet()) (*SharedCallback)(Data);
                });
        },
        [SharedCallback]()
        {
            if (SharedCallback->IsSet()) (*SharedCallback)(TArray<float>());
        });
}

void UDepthCameraComponent::AsyncGetPointCloudData(TFunction<void()> Callback)
{
    auto SharedCallback = MakeShared<TFunction<void()>>(MoveTemp(Callback));
    RunOnGameThread(this,
        [SharedCallback](UDepthCameraComponent* Self)
        {
            if (!Self->CheckComponentAndRenderTarget())
            {
                UE_LOG(LogDepthCamera, Warning,
                    TEXT("Component or RenderTarget not valid! Try to initialize them."));
                Self->InitializeRenderTargets();
                Self->SetCaptureComponent();
            }

            if (!Self->CaptureComponent)
            {
                if (SharedCallback->IsSet()) (*SharedCallback)();
                return;
            }

            Self->CaptureComponent->CaptureScene();

            const int32 W = Self->Width;
            const int32 H = Self->Height;
            TWeakObjectPtr<UDepthCameraComponent> WeakSelf(Self);
            Self->EnqueueReadback(
                [WeakSelf, W, H, SharedCallback](const void* Mapped, int32 RowPitchInPixels)
                {
                    TArray<float> LocalDepth;
                    UCameraBaseComponent::CopyFloat32(Mapped, RowPitchInPixels, W, H, LocalDepth);
                    if (UDepthCameraComponent* Strong = WeakSelf.Get())
                    {
                        Strong->DepthData = MoveTemp(LocalDepth);
                    }
                    if (SharedCallback->IsSet()) (*SharedCallback)();
                });
        },
        [SharedCallback]()
        {
            if (SharedCallback->IsSet()) (*SharedCallback)();
        });
}

TArray<FDCPoint> UDepthCameraComponent::GeneratePointCloud()
{
    TArray<FDCPoint> Points;
    if (DepthData.Num() != Width * Height)
    {
        return Points;
    }

    Points.Reserve(Width * Height);

    const float ClampedFOV = FMath::Clamp(FOV, 1.0f, 179.0f);
    // UE FOVAngle is horizontal FOV with square pixels (fx == fy).
    const float FocalLength = (Width * 0.5f) / FMath::Tan(FMath::DegreesToRadians(ClampedFOV * 0.5f));
    const float CenterX = Width * 0.5f;
    const float CenterY = Height * 0.5f;

    for (int32 Y = 0; Y < Height; ++Y)
    {
        for (int32 X = 0; X < Width; ++X)
        {
            const int32 Index = Y * Width + X;
            const float Depth = DepthData[Index];

            if (Depth > MinRange && Depth < MaxRange)
            {
                FDCPoint Point;
                Point.Location.X = ((X - CenterX) / FocalLength) * Depth;
                Point.Location.Y = ((Y - CenterY) / FocalLength) * Depth;
                Point.Location.Z = Depth;
                Points.Add(Point);
            }
        }
    }

    return Points;
}

void UDepthCameraComponent::VisualizePointCloud()
{
    PointCloudData = GeneratePointCloud();
}
