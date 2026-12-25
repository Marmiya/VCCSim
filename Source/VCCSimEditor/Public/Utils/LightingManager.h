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
* MERCHANTABILITY or FITNESS FOR A PARTICULAR PURPOSE. See the
* GNU Affero General Public License for more details.
*
* You should have received a copy of the GNU Affero General Public License
* along with this program. If not, see <https://www.gnu.org/licenses/>.
*/

#pragma once

#include "CoreMinimal.h"
#include "Utils/VCCSimSunPositionHelper.h"

class ADirectionalLight;
class UWorld;

/**
 * Manages scene lighting, including applying specific sun positions and simulating a day/night cycle.
 */
class VCCSIMEDITOR_API FLightingManager
{
public:
    FLightingManager();
    ~FLightingManager();

    /**
     * Finds the primary scene directional sun light using a unified priority order:
     * 1) Highest-intensity visible world-affecting directional light marked bAtmosphereSunLight,
     * 2) Highest-intensity visible world-affecting directional light,
     * 3) First directional light in World.
     */
    static ADirectionalLight* FindPrimarySunLight(UWorld* World);

    /**
     * Applies a specific lighting condition to the scene's main directional light.
     * @param ElevationDeg Sun elevation in degrees.
     * @param AzimuthDeg Sun azimuth in degrees.
     * @param bMarkDirty Whether to mark the light actor as modified.
     */
    void ApplyLightingCondition(float ElevationDeg, float AzimuthDeg, bool bMarkDirty = true);

    /**
     * Calculates the sun position based on the provided parameters and applies it.
     * @param Params The geographic and time parameters for the sun position calculation.
     * @return The calculated sun elevation and azimuth.
     */
    TPair<float, float> CalculateAndApplySunPosition(const FVCCSimSunPositionHelper::FSunParams& Params);
};
