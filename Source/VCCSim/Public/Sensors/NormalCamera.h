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
#include "GameFramework/Actor.h"
#include "SensorBase.h"
#include "Engine/TextureRenderTarget2D.h"
#include "Materials/MaterialInterface.h"
#include "RHIResources.h"
#include "NormalCamera.generated.h"

namespace NormalCameraDefaults
{
	constexpr int32 Width = 1920;
	constexpr int32 Height = 1080;
}

class FNormalCameraConfig: public FCameraConfig
{
public:
    FNormalCameraConfig()
    {
        Width = NormalCameraDefaults::Width;
        Height = NormalCameraDefaults::Height;
    }
};

UCLASS(ClassGroup = (VCCSIM), meta = (BlueprintSpawnableComponent))
class VCCSIM_API UNormalCameraComponent : public UCameraBaseComponent
{
    GENERATED_BODY()

public:
    UNormalCameraComponent();
    virtual void Configure(const FSensorConfig& Config) override final;

    UFUNCTION(BlueprintCallable, Category = "NormalCamera")
    void CaptureNormalScene();
    UFUNCTION(BlueprintCallable, Category = "NormalCamera")
    void CaptureNormalSceneAndProcess();
    virtual UTextureRenderTarget2D* GetRenderTarget() const override { return RenderTarget; }

    // For grpc server
    void AsyncGetNormalImageData(TFunction<void(const TArray<FFloat16Color>&)> Callback);

    // UCameraBaseComponent interface
    virtual ESensorType GetSensorType() const override { return ESensorType::NormalCamera; }
    virtual bool SupportsSSAA() const override { return true; }

protected:
    virtual void InitializeRenderTargets() override;
    virtual void SetCaptureComponent() const override;

    void ProcessNormalTexture(TFunction<void()> OnComplete);
    void ProcessNormalTextureParam(TFunction<void(const TArray<FFloat16Color>&)> OnComplete);

private:    
    TArray<FFloat16Color> NormalData;

    template<typename CallbackType>
    void ProcessNormalTextureTemplate(CallbackType&& Callback);
};

template<typename CallbackType>
void UNormalCameraComponent::ProcessNormalTextureTemplate(CallbackType&& Callback)
{
    if (!RenderTarget) { UE_LOG(LogTemp, Error, TEXT("NormalRenderTarget is null!")); return; }

    if (NormalData.Num() != Width * Height)
    {
        NormalData.SetNumUninitialized(Width * Height);
    }

    const int32 SSAA = GetSSAAFactor();
    struct FReadSurfaceContext
    {
        TArray<FFloat16Color>* OutData;
        FIntRect Rect;
        int32 OutW;
        int32 OutH;
        int32 SSAA;
    } Context { &NormalData, FIntRect(0, 0, Width * SSAA, Height * SSAA), Width, Height, SSAA };

    auto SharedCallback = MakeShared<std::decay_t<CallbackType>>(std::forward<CallbackType>(Callback));

    UTextureRenderTarget2D* RT = RenderTarget;

    ENQUEUE_RENDER_COMMAND(ReadNormalSurfaceCommand)(
        [RT, Context, SharedCallback](FRHICommandListImmediate& RHICmdList)
        {
            if (!RT) return;

            FTextureRenderTargetResource* RTRes = RT->GetRenderTargetResource();
            if (!RTRes) return;

            if (Context.SSAA <= 1)
            {
                RHICmdList.ReadSurfaceFloatData(
                    RTRes->GetRenderTargetTexture(),
                    Context.Rect,
                    *Context.OutData,
                    FReadSurfaceDataFlags()
                );
            }
            else
            {
                TArray<FFloat16Color> RawData;
                RHICmdList.ReadSurfaceFloatData(
                    RTRes->GetRenderTargetTexture(),
                    Context.Rect,
                    RawData,
                    FReadSurfaceDataFlags()
                );
                if (RawData.Num() == Context.Rect.Width() * Context.Rect.Height())
                {
                    UCameraBaseComponent::CopyOrDownsampleNormalFloat16(
                        RawData.GetData(), Context.Rect.Width(), Context.OutW, Context.OutH, Context.SSAA, *Context.OutData);
                }
            }

            if constexpr (std::is_invocable_v<std::decay_t<CallbackType>>)
            { (*SharedCallback)(); }
            else if constexpr (std::is_invocable_v<std::decay_t<CallbackType>, const TArray<FFloat16Color>&>)
            { (*SharedCallback)(*Context.OutData); }
        }
    );
}
