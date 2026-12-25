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

class AActor;

/**
 * Generates complex camera paths for scene capture.
 */
class VCCSIMEDITOR_API FPathGenerator
{
public:
    /** A vertical oriented bounding box: a rectangle in the XY plane that can yaw about the vertical
     *  axis, extruded over [MinZ, MaxZ]. Buildings are vertical prisms, so this hugs a rotated
     *  building far better than a world-axis AABB. AxisX is a unit horizontal vector; AxisY is its
     *  perpendicular; HalfXY are the half-extents along AxisX / AxisY. */
    struct FVerticalOBB
    {
        FVector   Center = FVector::ZeroVector;
        FVector2D AxisX  = FVector2D(1.f, 0.f);
        FVector2D HalfXY = FVector2D::ZeroVector;
        double    MinZ = 0.0;
        double    MaxZ = 0.0;
        bool      bValid = false;
    };

    /** One building to orbit: its world-space bounds (AABB + oriented OBB) and ALL its source
     *  actors (a building is often several static-mesh actors). Surface probing accepts
     *  a hit on ANY of these actors; they are never treated as occluders of their own
     *  building. Actors are only dereferenced on the game thread during ray-casting. */
    struct FOrbitTarget
    {
        FBox Bounds;
        FVerticalOBB OBB;
        TArray<TWeakObjectPtr<AActor>> Actors;
    };

    /** Geometric thresholds for telling buildings (orbit these) from ground/clutter (survey only),
     *  replacing the old name-based clutter filter. All distances in cm. */
    struct FBuildingDetectParams
    {
        float ConnectGap = 15.0f;            // two structure pieces merge only if their OBBs are
                                             // within this of touching — near-contact, not 1 m-near,
                                             // so gapped road clutter no longer joins a building.
        float MinBuildingHeight = 300.0f;    // cluster Z-extent to qualify as a building
        float MinBuildingFootprint = 300.0f; // min horizontal extent to qualify as a building
        // Ground = a mesh that is all three of: flat (not chunky/tall), wide (a real surface, not a
        // small prop), and low (its edge sits level with the adjacent terrain). All cm.
        float GroundFlatRatio = 0.5f;        // Z-extent / max-horizontal-extent above this => chunky
                                             // or tall (trash can, post, wall, tower) => NOT ground.
        float GroundMinFootprint = 500.0f;   // flat pieces narrower than this are small props
                                             // (flower bed, sign, bin) => NOT ground.
        float GroundMaxRise = 200.0f;        // edge surface within this of the adjacent terrain =>
                                             // ground; an elevated flat roof rises far above => structure.

        // Actors the user manually marked as ground in the panel. Treated as ground unconditionally
        // (skipping the geometric test) — the escape hatch for shapes the heuristic misses: jagged /
        // small-triangle tiles, or stepped surfaces with large height differences.
        TSet<const AActor*> ForcedGroundActors;
    };

    /** Which targets the top-down / oblique zigzag survey focuses on. */
    enum class ESurveyScope : uint8
    {
        /** Cover every enabled target actor (including ground). */
        AllTargets = 0,
        /** Skip open ground (auto-detected + manual Ground Actors); keep poses viewing non-ground targets + buffer skirt. */
        SkipGround,
        /** Only keep poses viewing detected buildings + buffer skirt (skips ground and scattered lawn clutter). */
        BuildingsOnly
    };

    /** Parameters for generating a conformal orbit path. */
    struct FConformalOrbitParams
    {
        /** Building clusters that receive facade/oblique orbit rings (geometric subset of the targets). */
        TArray<FOrbitTarget> Buildings;

        /** Every capture target (incl. ground/clutter) the region height map & void guard cover. */
        TArray<AActor*> SurveyTargets;

        /** Subset of targets that define the focus mask when SurveyScope != AllTargets
         *  (non-ground actors for SkipGround; detected building actors for BuildingsOnly). */
        TArray<AActor*> SurveyFocusTargets;

        FBox SurveyRegion = FBox(ForceInit);

        UWorld* World = nullptr;

        float Margin = 500.0f;
        float StartHeight = 200.0f;
        float CameraHFOV = 90.0f;
        FIntPoint CameraResolution = FIntPoint(1920, 1080);
        float HOverlap = 0.6f;
        float VOverlap = 0.6f;

        /** Forward/side overlap for the top-down zigzag region survey ONLY (independent of the facade
         *  orbit's HOverlap). Drives the survey strip spacing. */
        float SurveyHOverlap = 0.7f;

        /** Max yaw change between consecutive ring poses; larger turns get interpolated poses inserted. */
        float CornerYawStepDeg = 15.0f;

        /** Extra downward-pitched rings above the top ring, filling the pitch gap
         *  between the horizontal orbit rings and the nadir grid. */
        int32 NumObliqueRings = 2;

        bool bIncludeNadir = true;
        ESurveyScope SurveyScope = ESurveyScope::AllTargets;
        /** Extra horizontal skirt (cm) dilated around SurveyFocusTargets when SurveyScope != AllTargets. */
        float SurveyGroundBuffer = 500.0f;
        float NadirAltitude = 500.0f;
        float NadirTiltAngle = 45.0f;

        /** Opt-in 5-lens oblique survey: a straight-down nadir pass PLUS four passes tilted by
         *  NadirTiltAngle toward ±X/±Y. Default off => a single lens pitched by NadirTiltAngle
         *  (lighter); set NadirTiltAngle to 0 for that single lens to look straight down. */
        bool bIncludeOblique = false;

        /** Opt-in: also generate the per-building facade orbit rings (default off => region survey only). */
        bool bSideOrbit = false;
    };

    /** The output of a path generation operation. */
    struct FGeneratedPath
    {
        TArray<FVector> Positions;
        TArray<FRotator> Rotations;
    };

    /** Delegate called upon completion of asynchronous path generation. */
    DECLARE_DELEGATE_OneParam(FOnPathGenerated, const FGeneratedPath&);

    /**
     * Asynchronously generates a conformal orbit path around the specified target.
     * Performs ray-casting on the game thread, then heavy geometry processing on a background thread,
     * and finally calls the completion delegate back on the game thread.
     *
     * @param Params The parameters for path generation.
     * @param OnComplete The delegate to call when path generation is finished.
     */
    void GenerateConformalOrbit(const FConformalOrbitParams& Params, FOnPathGenerated OnComplete);

    /** True for a ground / terrain / road mesh. Three tests, all must hold: (1) flat — not chunky or
     *  tall (rejects bins, posts, walls, towers); (2) wide — a real surface, not a small prop
     *  (rejects flower beds, signs); (3) low — its surface at each footprint EDGE is level with the
     *  terrain just outside that edge (rejects elevated flat roofs; handles big sloped tiles, which
     *  are level with their neighbours, and buildings with no ground modelled beneath them, since the
     *  terrain is read just OUTSIDE the footprint via penetrating traces). Ground bridges buildings
     *  into one cluster, so it is kept out of DetectBuildings (still surveyed). Needs World. */
    static bool IsGroundLikeActor(UWorld* World, const AActor* Actor, const FBuildingDetectParams& Params);

    /** Drop ground-like meshes, cluster the remaining structures by proximity, and return only the
     *  clusters whose merged bounds pass the building height/footprint thresholds. These are the
     *  buildings to orbit; everything else is covered by the region survey only. */
    static TArray<FOrbitTarget> DetectBuildings(
        UWorld* World, const TArray<AActor*>& Actors, const FBuildingDetectParams& Params);

    /** Cached wrapper around DetectBuildings. The collision-based clustering is expensive, so the
     *  result is memoised and only recomputed when the actor set, any actor's transform, or the
     *  detection params change. Shared by Highlight Targets and path generation, which run the same
     *  detection back-to-back — they now compute it once and reuse. Game-thread only. */
    static TArray<FOrbitTarget> DetectBuildingsCached(
        UWorld* World, const TArray<AActor*>& Actors, const FBuildingDetectParams& Params);

    /** Drop the DetectBuildingsCached memo (e.g. when geometry changed without an actor transform
     *  change). The next DetectBuildingsCached call recomputes. */
    static void InvalidateBuildingCache();

    /** Minimum-area vertical OBB hugging an actor's footprint — the exact box DetectBuildings tests for
     *  connectivity. Exposed so editor tooling can visualise the real connectivity box (not the AABB). */
    static FVerticalOBB BuildActorOBB(const AActor* Actor);
};
