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

DEFINE_LOG_CATEGORY_STATIC(LogRGBLinearCamera, Log, All);

#include "Sensors/RGBLinearCamera.h"
#include "RenderingThread.h"
#include "Async/AsyncWork.h"
#include "Windows/WindowsHWrapper.h"
#include "RHI.h"

URGBLinearCameraComponent::URGBLinearCameraComponent()
{
}

void URGBLinearCameraComponent::Configure(const FSensorConfig& Config)
{
    if (!bBPConfigured)
    {
        const auto RGBLinearConfig = static_cast<const FRGBLinearCameraConfig&>(Config);
        FOV = RGBLinearConfig.FOV;
        Width = RGBLinearConfig.Width;
        Height = RGBLinearConfig.Height;
    }

    RecordInterval = Config.RecordInterval;

    ComputeIntrinsics();
    InitializeRenderTargets();
    SetCaptureComponent();
}

void URGBLinearCameraComponent::SetCaptureComponent() const
{
    Super::SetCaptureComponent();

    CaptureComponent->CaptureSource = SCS_SceneColorHDR;
    CaptureComponent->bAlwaysPersistRenderingState = true;

    CaptureComponent->ShowFlags.SetAntiAliasing(false);
    CaptureComponent->ShowFlags.SetMotionBlur(false);

    FPostProcessSettings& PP = CaptureComponent->PostProcessSettings;
    PP.bOverride_AutoExposureMethod = true;
    PP.AutoExposureMethod = AEM_Manual;
    PP.bOverride_AutoExposureBias = true;
    PP.AutoExposureBias = 0.0f;
}

void URGBLinearCameraComponent::InitializeRenderTargets()
{
    const FIntPoint RTSize = GetRenderTargetSize();
    RenderTarget = NewObject<UTextureRenderTarget2D>(this);
    RenderTarget->RenderTargetFormat = RTF_RGBA16f;
    RenderTarget->bForceLinearGamma = true;
    RenderTarget->SRGB = false;
    RenderTarget->bAutoGenerateMips = false;
    RenderTarget->InitCustomFormat(RTSize.X, RTSize.Y, PF_FloatRGBA, true);
}

void URGBLinearCameraComponent::AsyncGetRGBLinearImageData(
    TFunction<void(const TArray<FFloat16Color>&)> Callback)
{
    auto SharedCallback = MakeShared<TFunction<void(const TArray<FFloat16Color>&)>>(MoveTemp(Callback));
    RunOnGameThread(this,
        [SharedCallback](URGBLinearCameraComponent* Self)
        {
            if (!Self->CheckComponentAndRenderTarget())
            {
                UE_LOG(LogRGBLinearCamera, Warning,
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
                    UCameraBaseComponent::CopyOrDownsampleFloat16Linear(Mapped, RowPitchInPixels, W, H, SSAA, Data);
                    if (SharedCallback->IsSet()) (*SharedCallback)(Data);
                });
        },
        [SharedCallback]()
        {
            if (SharedCallback->IsSet()) (*SharedCallback)(TArray<FFloat16Color>());
        });
}
