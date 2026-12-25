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
 * along with this program. If not, see <https://www.gnu.org/licenses/>.
*/

#pragma once

#include "CoreMinimal.h"
#include "Widgets/SWidget.h"
#include "Widgets/Input/SButton.h"
#include "Widgets/Input/SComboBox.h"
#include "Widgets/Input/SEditableTextBox.h"
#include "Engine/TimerHandle.h"
#include "Utils/CaptureReuseManifest.h"
#include "Utils/CaptureSessionCheckpoint.h"

class AFlashPawn;
class FPathGenerator;
class FImageCaptureService;
class FVCCSimPanelSelection;
class FLightingManager;
class FGTMaterialExporter;

DECLARE_DELEGATE_OneParam(FOnCaptureSessionComplete, bool /*bSuccess*/);

/**
 * Dedicated panel for Path Configuration, Lighting Schedule, and Dataset Image Capture.
 */
class VCCSIMEDITOR_API FVCCSimPanelPathImageCapture
    : public TSharedFromThis<FVCCSimPanelPathImageCapture>
{
public:
    FVCCSimPanelPathImageCapture();
    ~FVCCSimPanelPathImageCapture();

    void Initialize();
    void Cleanup();
    void OnMapChanged();
    TSharedRef<SWidget> CreatePathImageCapturePanel();

    void SetSelectionManager(TSharedPtr<FVCCSimPanelSelection> InSelectionManager);

    bool IsAutoCaptureInProgress() const { return bAutoCaptureInProgress; }
    bool IsDatasetCaptureInProgress() const { return bDatasetCaptureInProgress; }

    bool StartCaptureSession(
        const FString& TargetDirectory,
        bool bRgbOnly,
        FOnCaptureSessionComplete OnComplete);

    bool CanRunDatasetCapture(FString& OutReason) const;
    FString ComputePathPoseKey() const;
    void StopAutoCapture();
    bool IsCaptureWindowComplete(const FString& Dir, bool bRgbOnly) const;

    // UI collapsible-card persistence accessors
    bool IsPathGenSectionExpanded() const { return bPathGenSectionExpanded; }
    void SetPathGenSectionExpanded(bool bExpanded) { bPathGenSectionExpanded = bExpanded; }
    bool IsPosePreviewSectionExpanded() const { return bPosePreviewSectionExpanded; }
    void SetPosePreviewSectionExpanded(bool bExpanded) { bPosePreviewSectionExpanded = bExpanded; }
    bool IsLightingScheduleExpanded() const { return bLightingScheduleExpanded; }
    void SetLightingScheduleExpanded(bool bExpanded) { bLightingScheduleExpanded = bExpanded; }

    void LoadFromConfigManager();
    void SaveToConfigManager() const;

    // UI Construction (implemented in _UI.cpp)
    TSharedRef<SWidget> CreatePathConfigSection();
    TSharedRef<SWidget> CreateImageCaptureSection();
    TSharedRef<SWidget> CreatePoseFileButtons();
    TSharedRef<SWidget> CreatePoseActionButtons();
    TSharedRef<SWidget> CreateMovementButtons();
    TSharedRef<SWidget> CreateCaptureButtons();
    TSharedRef<SWidget> CreateDatasetConfigSection();
    TSharedRef<SWidget> CreateLightingScheduleSection();
    TSharedRef<SWidget> CreateLightingEntry(int32 Index);
    TSharedRef<SWidget> CreateSunPositionCalculatorWidget();
    TSharedRef<SWidget> CreateDatasetCaptureSection();

private:
    FReply OnGeneratePosesClicked();
    FReply OnLoadPoseClicked();
    FReply OnSavePoseClicked();
    FReply OnTogglePathVisualizationClicked();
    FReply OnCaptureImagesClicked();

    void GeneratePosesAroundTarget();

    void LoadPredefinedPose();
    void SaveGeneratedPose();
    void WritePosesToFile(const TArray<FVector>& Positions, const TArray<FRotator>& Rotations, const FString& FilePath);

    void UpdatePathVisualization();
    void ShowPathVisualization();
    void HidePathVisualization();

    void CaptureImageFromCurrentPose();
    bool StartAutoCapture();
    void TickCaptureSession();
    void FinishCaptureSession(bool bSuccess);
    void SyncDatasetCaptureButtonStyle();

    static FString GetTimestampedFilename();

    // Dataset Configuration
    FReply OnBrowseOutputDirClicked();

    // Lighting Schedule
    FReply OnApplyLightingClicked(int32 Index);
    FReply OnCalculateSunPositionClicked();
    FReply OnFillFromSunPositionClicked();

    // Dataset Capture
    FReply OnCaptureDatasetClicked();
    FCaptureSessionCheckpoint BuildCaptureCheckpoint(const FString& InBatchTimestamp) const;
    bool DecideAndStartCapture(const FString& CaptureDir);
    void StartNextBatchCapture();
    void OnDatasetCaptureFinished(bool bSuccess, FString CaptureDirectory);
    FString GetDatasetCapturesRoot() const;
    FString MakeNextCaptureDirectory() const;

    FReply OnResumeCaptureClicked();
    bool HasResumableCapture() const;

    bool RunGTMaterialExportChecked(const FString& BaseDir, bool bBakedTexturedMesh, bool bShowNotifications);
    bool StartGTMaterialExport(const FString& BaseDir);
    FReply OnExportTexturedMeshClicked();

    // Live widgets referenced programmatically
    TSharedPtr<SComboBox<TSharedPtr<FString>>> SurveyScopeComboBox;
    TArray<TSharedPtr<FString>> SurveyScopeOptions;
    TSharedPtr<SButton> VisualizePathButton;
    TSharedPtr<SButton> AutoCaptureButton;
    TSharedPtr<SButton> CaptureDatasetButton;
    TSharedPtr<SEditableTextBox> OutputDirTextBox;
    TSharedPtr<SEditableTextBox> SceneNameTextBox;

    static constexpr int32 NumLightingConditions = 5;

    // Path & capture parameters
    float OrbitMargin = 500.0f;
    float OrbitStartHeight = 200.0f;
    float OrbitCameraHFOV = 90.0f;
    float OrbitHOverlap = 0.60f;
    float OrbitVOverlap = 0.60f;
    float OrbitSurveyOverlap = 0.70f;
    float OrbitNadirAlt = 500.0f;
    float OrbitNadirTiltAngle = 45.0f;
    bool bOrbitIncludeSurvey = true;
    int32 OrbitSurveyScope = 0;           // 0=AllTargets, 1=SkipGround, 2=BuildingsOnly
    float OrbitSurveyBuffer = 500.0f;     // cm (shown in UI as meters)
    bool bOrbitIncludeOblique = false;
    int32 OrbitObliqueRings = 2;
    bool bOrbitSideOrbit = false;
    float CaptureTickInterval = 0.2f;

    bool bPathVisualized = false;
    bool bPathNeedsUpdate = true;
    TWeakObjectPtr<AActor> PathVisualizationActor;

    bool bAutoCaptureInProgress = false;
    bool bGenerationInProgress = false;
    bool bGameViewChangedForCapture = false;
    bool bSessionRgbOnly = false;
    bool bDrainingCaptureJobs = false;
    bool bSessionCancelled = false;
    int32 PoseWarmupRemaining = 0;
    int32 PoseWarmupFrames = 3;
    TArray<bool> SessionCompleted;
    FOnCaptureSessionComplete SessionCompleteDelegate;
    FTimerHandle AutoCaptureTimerHandle;
    FString SaveDirectory;

    bool bPathGenSectionExpanded = true;
    bool bPosePreviewSectionExpanded = true;

    // Dataset Configuration / Lighting Schedule / Dataset Capture state
    FString OutputDirectory;
    FString SceneName = TEXT("Scene_A");

    bool bLightingScheduleExpanded = false;
    float LightingElevation[NumLightingConditions] = { 20.f, 70.f, 35.f, 85.f, 15.f };
    float LightingAzimuth[NumLightingConditions]   = { 30.f, 110.f, 190.f, 250.f, 320.f };
    bool  bLightingSelected[NumLightingConditions] = {};

    float SunCalcLatitude  = 22.52933f;
    float SunCalcLongitude = 113.94092f;
    float SunCalcTimeZone  = 8.0f;
    int32 SunCalcYear      = 2026;
    int32 SunCalcMonth     = 3;
    int32 SunCalcDay       = 20;
    int32 SunCalcHour      = 10;
    int32 SunCalcMinute    = 0;
    int32 SunCalcFillSlot  = 1;
    float SunCalcElevation = 0.f;
    float SunCalcAzimuth   = 0.f;

    int32 GTTextureResolution = 2048;
    bool  bOutputImages = true;
    bool  bOutputMesh   = true;
    bool  bUseCaptureReuse = true;

    bool bDatasetCaptureInProgress = false;
    bool bBatchCapture = false;
    FString BatchCaptureTimestamp;
    TArray<int32> LightingCaptureQueue;

    FString PendingCaptureName;
    FCaptureReuseEntry PendingReuseEntry;
    FCaptureSessionCheckpoint ActiveCheckpoint;

    TSharedPtr<FLightingManager> LightingManager;
    TSharedPtr<FGTMaterialExporter> GTMaterialExporter;

    TWeakPtr<FVCCSimPanelSelection> SelectionManager;
    TSharedPtr<FPathGenerator> PathGenerator;
    TSharedPtr<FImageCaptureService> ImageCaptureService;
};
