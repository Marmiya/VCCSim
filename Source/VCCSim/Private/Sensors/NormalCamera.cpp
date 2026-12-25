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

DEFINE_LOG_CATEGORY_STATIC(LogNormalCamera, Log, All);

#include "Sensors/NormalCamera.h"
#include "RenderingThread.h"
#include "Async/AsyncWork.h"
#include "Windows/WindowsHWrapper.h"
#include "RHI.h"

UNormalCameraComponent::UNormalCameraComponent()
{
}

void UNormalCameraComponent::Configure(const FSensorConfig& Config)
{
    if (!bBPConfigured)
    {
        const auto NormalConfig = static_cast<const FNormalCameraConfig&>(Config);
        FOV = NormalConfig.FOV;
        Width = NormalConfig.Width;
        Height = NormalConfig.Height;
    }

    RecordInterval = Config.RecordInterval;

    ComputeIntrinsics();
    InitializeRenderTargets();
    SetCaptureComponent();
}

void UNormalCameraComponent::SetCaptureComponent() const
{
    Super::SetCaptureComponent();
    
    CaptureComponent->CaptureSource = SCS_Normal;
    CaptureComponent->bAlwaysPersistRenderingState = true;
    
    CaptureComponent->ShowFlags.DisableFeaturesForUnlit();
    CaptureComponent->ShowFlags.SetAntiAliasing(false);
    CaptureComponent->ShowFlags.SetMotionBlur(false);
}

void UNormalCameraComponent::InitializeRenderTargets()
{
    const FIntPoint RTSize = GetRenderTargetSize();
    RenderTarget = NewObject<UTextureRenderTarget2D>(this);
    RenderTarget->RenderTargetFormat = RTF_RGBA16f;
    RenderTarget->bAutoGenerateMips = false;
    RenderTarget->InitCustomFormat(RTSize.X, RTSize.Y, PF_FloatRGBA, true);
}

void UNormalCameraComponent::CaptureNormalScene()
{
    RunOnGameThread(this, [](UNormalCameraComponent* Self)
    {
        if (!Self->CheckComponentAndRenderTarget())
        {
            UE_LOG(LogNormalCamera, Warning,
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

void UNormalCameraComponent::CaptureNormalSceneAndProcess()
{
    AsyncGetNormalImageData([](const TArray<FFloat16Color>&) {});
}

void UNormalCameraComponent::AsyncGetNormalImageData(
    TFunction<void(const TArray<FFloat16Color>&)> Callback)
{
    auto SharedCallback = MakeShared<TFunction<void(const TArray<FFloat16Color>&)>>(MoveTemp(Callback));
    RunOnGameThread(this,
        [SharedCallback](UNormalCameraComponent* Self)
        {
            if (!Self->CheckComponentAndRenderTarget())
            {
                UE_LOG(LogNormalCamera, Warning,
                    TEXT("Component or RenderTarget not valid! Try to initialize them."));
                Self->InitializeRenderTargets();
                Self->SetCaptureComponent();
            }

            if (!Self->CaptureComponent)
            {
                if (SharedCallback->IsSet()) (*SharedCallback)(TArray<FFloat16Color>());
                return;
            }

            Self->CaptureComponent->CaptureScene();

            const int32 W = Self->Width;
            const int32 H = Self->Height;
            const int32 SSAA = Self->GetSSAAFactor();
            Self->EnqueueReadback(
                [W, H, SSAA, SharedCallback](const void* Mapped, int32 RowPitchInPixels)
                {
                    TArray<FFloat16Color> Data;
                    UCameraBaseComponent::CopyOrDownsampleNormalFloat16(Mapped, RowPitchInPixels, W, H, SSAA, Data);
                    if (SharedCallback->IsSet()) (*SharedCallback)(Data);
                });
        },
        [SharedCallback]()
        {
            if (SharedCallback->IsSet()) (*SharedCallback)(TArray<FFloat16Color>());
        });
}