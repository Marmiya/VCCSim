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
#include "SegmentationCamera.generated.h"

namespace SegmentationCameraDefaults
{
	constexpr int32 Width = 512;
	constexpr int32 Height = 512;
	constexpr float MaxRange = 10000.0f;
}

class FSegmentationCameraConfig : public FCameraConfig
{
public:
    float MaxRange = SegmentationCameraDefaults::MaxRange;

    FSegmentationCameraConfig()
    {
        Width = SegmentationCameraDefaults::Width;
        Height = SegmentationCameraDefaults::Height;
    }
};

UCLASS(ClassGroup = (VCCSIM), meta = (BlueprintSpawnableComponent))
class VCCSIM_API USegCameraComponent : public UCameraBaseComponent
{
    GENERATED_BODY()

public:
    USegCameraComponent();
    virtual void Configure(const FSensorConfig& Config) override final;
    FString CameraName;
    
    UFUNCTION(BlueprintCallable, Category = "SegmentationCamera")
    void CaptureSegmentationScene();

    UPROPERTY(EditAnywhere, BlueprintReadWrite, Category = "SegmentationCamera|Config")
    UMaterialInterface* SegmentationMaterial = nullptr;
    
    virtual UTextureRenderTarget2D* GetRenderTarget() const override { return RenderTarget; }

    // For GRPC call
    void AsyncGetSegmentationImageData(TFunction<void(const TArray<FColor>&)> Callback);

    // UCameraBaseComponent interface
    virtual ESensorType GetSensorType() const override { return ESensorType::SegmentationCamera; }

protected:
    virtual void InitializeRenderTargets() override;
    virtual void SetCaptureComponent() const override;
};