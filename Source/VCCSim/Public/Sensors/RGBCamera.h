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
#include "RGBCamera.generated.h"

namespace RGBCameraDefaults
{
	constexpr float FOV = 90.0f;
	constexpr int32 Width = 512;
	constexpr int32 Height = 512;
}

class FRGBCameraConfig : public FCameraConfig
{
public:
    FRGBCameraConfig()
    {
        FOV = RGBCameraDefaults::FOV;
        Width = RGBCameraDefaults::Width;
        Height = RGBCameraDefaults::Height;
    }
};

class UInsMeshHolder;

UCLASS(ClassGroup = (VCCSIM), meta = (BlueprintSpawnableComponent))
class VCCSIM_API URGBCameraComponent : public UCameraBaseComponent
{
    GENERATED_BODY()

public:
    URGBCameraComponent() = default;
    virtual void Configure(const FSensorConfig& Config) override final;
    void SetIgnoreLidar(UInsMeshHolder* MeshHolder);

    FString CameraName;

    UFUNCTION(BlueprintCallable, Category = "RGBCamera")
    void CaptureRGBScene();
    
    // For grpc service
    void AsyncGetRGBImageData(TFunction<void(const TArray<FColor>&)> Callback);

    // UCameraBaseComponent interface
    virtual UTextureRenderTarget2D* GetRenderTarget() const override { return RenderTarget; }
    virtual ESensorType GetSensorType() const override { return ESensorType::RGBCamera; }
    
protected:
    virtual void InitializeRenderTargets() override;
    virtual void SetCaptureComponent() const override;
};