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

#include "Sensors/RGBCamera.h"
#include "Async/AsyncWork.h"
#include "Windows/WindowsHWrapper.h"
#include "Utils/InsMeshHolder.h"
#include "Components/InstancedStaticMeshComponent.h"

void URGBCameraComponent::Configure(const FSensorConfig& Config)
{
    if (!bBPConfigured)
    {
        const auto RGBDepthConfig = static_cast<const FRGBCameraConfig&>(Config);
        FOV = RGBDepthConfig.FOV;
        Width = RGBDepthConfig.Width;
        Height = RGBDepthConfig.Height;
    }

    RecordInterval = Config.RecordInterval;

    ComputeIntrinsics();
    InitializeRenderTargets();
    SetCaptureComponent();
}

void URGBCameraComponent::SetIgnoreLidar(UInsMeshHolder* MeshHolder)
{
    if (!CaptureComponent || !MeshHolder) return;
    CaptureComponent->HideComponent(MeshHolder->GetInstancedMeshComponent());
    CaptureComponent->HideComponent(MeshHolder->GetInstancedMeshComponentColor());
}

void URGBCameraComponent::SetCaptureComponent() const
{
    Super::SetCaptureComponent();

    CaptureComponent->CaptureSource = SCS_FinalColorLDR;
    CaptureComponent->bAlwaysPersistRenderingState = true;
    CaptureComponent->PrimaryComponentTick.bCanEverTick = true;
    CaptureComponent->bRenderInMainRenderer = true;
    
    auto& SF = CaptureComponent->ShowFlags;
    SF.SetMotionBlur(false);
    SF.SetDepthOfField(false);
    SF.SetLensFlares(false);
    SF.SetVignette(false);
    SF.SetGrain(false);
    
    SF.SetGlobalIllumination(true);
    SF.SetLumenGlobalIllumination(true);
    SF.SetReflectionEnvironment(true);
    SF.SetLumenReflections(true);
    CaptureComponent->bUseRayTracingIfEnabled = true;
}

void URGBCameraComponent::InitializeRenderTargets()
{
    RenderTarget = NewObject<UTextureRenderTarget2D>(this);
    RenderTarget->bForceLinearGamma = false;
    RenderTarget->SRGB = true;
    RenderTarget->TargetGamma = 0.0f;
    RenderTarget->RenderTargetFormat = RTF_RGBA8_SRGB;
    RenderTarget->bGPUSharedFlag = true;
    RenderTarget->bAutoGenerateMips = false;
    RenderTarget->InitCustomFormat(Width, Height, PF_B8G8R8A8, false);
}

void URGBCameraComponent::CaptureRGBScene()
{
    RunOnGameThread(this, [](URGBCameraComponent* Self)
    {
        if (!Self->CheckComponentAndRenderTarget())
        {
            UE_LOG(LogCameraSensor, Warning,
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

void URGBCameraComponent::AsyncGetRGBImageData(
    TFunction<void(const TArray<FColor>&)> Callback)
{
    auto SharedCallback = MakeShared<TFunction<void(const TArray<FColor>&)>>(MoveTemp(Callback));
    RunOnGameThread(this,
        [SharedCallback](URGBCameraComponent* Self)
        {
            if (!Self->CheckComponentAndRenderTarget())
            {
                UE_LOG(LogCameraSensor, Warning,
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
                    if (SharedCallback->IsSet()) (*SharedCallback)(Data);
                });
        },
        [SharedCallback]()
        {
            if (SharedCallback->IsSet()) (*SharedCallback)(TArray<FColor>());
        });
}