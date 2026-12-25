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

DEFINE_LOG_CATEGORY_STATIC(LogSegmentCamera, Log, All);

#include "Sensors/SegmentationCamera.h"
#include "RenderingThread.h"
#include "UObject/ConstructorHelpers.h"
#include "Engine/World.h"
#include "TimerManager.h"

USegCameraComponent::USegCameraComponent()
{
    static ConstructorHelpers::FObjectFinder<UMaterialInterface> DefaultSegMat(
        TEXT("/VCCSim/Materials/M_Segmentation.M_Segmentation"));
    if (DefaultSegMat.Succeeded())
    {
        SegmentationMaterial = DefaultSegMat.Object;
    }
}

void USegCameraComponent::Configure(const FSensorConfig& Config)
{
    if (!bBPConfigured)
    {
        auto SegConfig = static_cast<const FSegmentationCameraConfig&>(Config);
        FOV = SegConfig.FOV;
        Width = SegConfig.Width;
        Height = SegConfig.Height;
    }

    RecordInterval = Config.RecordInterval;

    ComputeIntrinsics();
    InitializeRenderTargets();
    SetCaptureComponent();

    if (CheckComponentAndRenderTarget())
    {
        RunOnGameThread(this, [](USegCameraComponent* Self)
        {
            if (UWorld* World = Self->GetWorld())
            {
                TWeakObjectPtr<USegCameraComponent> WeakSelf(Self);
                World->GetTimerManager().SetTimerForNextTick([WeakSelf]()
                {
                    if (USegCameraComponent* Strong = WeakSelf.Get())
                    {
                        Strong->CaptureSegmentationScene();
                    }
                });
            }
        });
    }
}

void USegCameraComponent::InitializeRenderTargets()
{
    RenderTarget = NewObject<UTextureRenderTarget2D>(this);
    RenderTarget->RenderTargetFormat = RTF_RGBA8;
    RenderTarget->bAutoGenerateMips = false;
    RenderTarget->InitCustomFormat(Width, Height, PF_B8G8R8A8, true);
}

void USegCameraComponent::SetCaptureComponent() const
{
    Super::SetCaptureComponent();

    CaptureComponent->CaptureSource = SCS_FinalColorLDR;
    CaptureComponent->bAlwaysPersistRenderingState = true;
    
    CaptureComponent->ShowFlags.DisableFeaturesForUnlit();
    CaptureComponent->ShowFlags.SetPostProcessing(true); 
    CaptureComponent->ShowFlags.SetPostProcessMaterial(true);
    CaptureComponent->ShowFlags.SetAntiAliasing(false);
    CaptureComponent->ShowFlags.SetMotionBlur(false);
    
    if (SegmentationMaterial)
    {
        CaptureComponent->PostProcessSettings.WeightedBlendables.Array.Empty();
        FWeightedBlendable WeightedBlendable;
        WeightedBlendable.Object = SegmentationMaterial;
        WeightedBlendable.Weight = 1.f;
        CaptureComponent->PostProcessSettings.WeightedBlendables.Array.Add(WeightedBlendable);
    }
    else
    {
        UE_LOG(LogSegmentCamera, Error, TEXT("Segmentation material not set!"));
    }
}

void USegCameraComponent::CaptureSegmentationScene()
{
    RunOnGameThread(this, [](USegCameraComponent* Self)
    {
        if (!Self->CheckComponentAndRenderTarget())
        {
            UE_LOG(LogSegmentCamera, Warning,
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

void USegCameraComponent::AsyncGetSegmentationImageData(
    TFunction<void(const TArray<FColor>&)> Callback)
{
    auto SharedCallback = MakeShared<TFunction<void(const TArray<FColor>&)>>(MoveTemp(Callback));
    RunOnGameThread(this,
        [SharedCallback](USegCameraComponent* Self)
        {
            if (!Self->CheckComponentAndRenderTarget())
            {
                UE_LOG(LogSegmentCamera, Warning,
                    TEXT("Component or RenderTarget not valid! Try to initialize them."));
                Self->InitializeRenderTargets();
                Self->SetCaptureComponent();
            }

            if (!Self->CaptureComponent)
            {
                if (SharedCallback->IsSet()) (*SharedCallback)(TArray<FColor>());
                return;
            }

            Self->CaptureComponent->CaptureScene();

            const int32 W = Self->Width;
            const int32 H = Self->Height;
            Self->EnqueueReadback(
                [W, H, SharedCallback](const void* Mapped, int32 RowPitchInPixels)
                {
                    TArray<FColor> Data;
                    UCameraBaseComponent::CopyOrDownsampleColorSRGB(Mapped, RowPitchInPixels, W, H, 1, Data);
                    for (FColor& Px : Data) { Px.A = 255; }
                    if (SharedCallback->IsSet()) (*SharedCallback)(Data);
                });
        },
        [SharedCallback]()
        {
            if (SharedCallback->IsSet()) (*SharedCallback)(TArray<FColor>());
        });
}