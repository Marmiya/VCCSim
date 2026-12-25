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
#include "RHIGPUReadback.h"
#include "DepthCamera.generated.h"

namespace DepthCameraDefaults
{
	constexpr int32 Width = 1920;
	constexpr int32 Height = 1080;
	constexpr float MaxRange = 10000.0f;
	constexpr float MinRange = 0.0f;
}

class FDepthCameraConfig: public FCameraConfig
{
public:
    float MaxRange = DepthCameraDefaults::MaxRange;
    float MinRange = DepthCameraDefaults::MinRange;

    FDepthCameraConfig()
    {
        Width = DepthCameraDefaults::Width;
        Height = DepthCameraDefaults::Height;
    }
};

struct FDCPoint
{
    FVector Location;
    FDCPoint() : Location(FVector::ZeroVector){}
};

UCLASS(ClassGroup = (VCCSIM), meta = (BlueprintSpawnableComponent))
class VCCSIM_API UDepthCameraComponent : public UCameraBaseComponent
{
    GENERATED_BODY()

public:
    UDepthCameraComponent() = default;
    virtual void Configure(const FSensorConfig& Config) override final;

    UFUNCTION(BlueprintCallable, Category = "DepthCamera")
    void CaptureDepthScene();
    UFUNCTION(BlueprintCallable, Category = "DepthCamera")
    void CaptureDepthSceneAndProcess();
    virtual UTextureRenderTarget2D* GetRenderTarget() const override { return RenderTarget; }

    // For grpc server
    void AsyncGetDepthImageData(TFunction<void(const TArray<float>&)> Callback);
    void AsyncGetPointCloudData(TFunction<void()> Callback);
    
    UFUNCTION(BlueprintCallable, Category = "RGBDCamera")
    void VisualizePointCloud();
    TArray<FDCPoint> GeneratePointCloud();

    // UCameraBaseComponent interface
    virtual ESensorType GetSensorType() const override { return ESensorType::DepthCamera; }

    UPROPERTY(EditAnywhere, BlueprintReadWrite, Category = "DepthCamera|Config")
    float MaxRange = DepthCameraDefaults::MaxRange;

    UPROPERTY(EditAnywhere, BlueprintReadWrite, Category = "DepthCamera|Config")
    float MinRange = DepthCameraDefaults::MinRange;

protected:
    virtual void InitializeRenderTargets() override;
    virtual void SetCaptureComponent() const override;

private:
    TArray<float> DepthData;
    TArray<FDCPoint> PointCloudData;
};
