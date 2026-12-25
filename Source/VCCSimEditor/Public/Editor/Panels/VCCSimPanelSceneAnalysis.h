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

class ASceneAnalysisManager;
class FVCCSimPanelSelection;
class SButton;

/**
 * Scene Analysis Panel - Modular panel for scene analysis functionality.
 * Handles scene scanning, safe zone generation, coverage analysis, and complexity analysis.
 */
class VCCSIMEDITOR_API FVCCSimPanelSceneAnalysis
{
public:
    FVCCSimPanelSceneAnalysis() = default;
    ~FVCCSimPanelSceneAnalysis();

    void Initialize(TSharedPtr<FVCCSimPanelSelection> InSelectionManager);
    void Cleanup();
    void OnMapChanged();
    TSharedRef<SWidget> CreateSceneAnalysisPanel();

    TWeakObjectPtr<ASceneAnalysisManager> GetSceneAnalysisManager() const { return SceneAnalysisManager; }
    bool IsSceneAnalysisSectionExpanded() const { return bSceneAnalysisSectionExpanded; }
    void SetSceneAnalysisSectionExpanded(bool bExpanded) { bSceneAnalysisSectionExpanded = bExpanded; }

private:
    bool bSceneAnalysisSectionExpanded = false;

    TSharedPtr<SButton> VisualizeSafeZoneButton;
    TSharedPtr<SButton> VisualizeCoverageButton;
    TSharedPtr<SButton> VisualizeComplexityButton;

    bool bUseLimited = false;
    float SafeDistance = 200.0f;
    float LimitedMinX = 0.0f;
    float LimitedMaxX = 5000.0f;
    float LimitedMinY = -9500.0f;
    float LimitedMaxY = -7000.0f;
    float LimitedMinZ = -20.0f;
    float LimitedMaxZ = 2000.0f;

    TWeakObjectPtr<ASceneAnalysisManager> SceneAnalysisManager = nullptr;
    bool bNeedScan = true;
    bool bGenSafeZone = true;
    bool bSafeZoneVisualized = false;
    bool bInitCoverage = true;
    bool bGenCoverage = true;
    bool bCoverageVisualized = false;
    bool bAnalyzeComplexity = true;
    bool bComplexityVisualized = false;

    TWeakPtr<FVCCSimPanelSelection> SelectionManager;

    void InitializeSceneAnalysisManager();
    void ResetWorkflowState();
    void OnUseLimitedToggleChanged(ECheckBoxState NewState);

    FReply OnToggleSafeZoneVisualizationClicked();
    FReply OnToggleCoverageVisualizationClicked();
    FReply OnToggleComplexityVisualizationClicked();

    TSharedRef<SWidget> CreateLimitedRegionControls();
    TSharedRef<SWidget> CreateSceneOperationButtons();
    TSharedRef<SWidget> CreateSafeZoneButtons();
    TSharedRef<SWidget> CreateCoverageButtons();
    TSharedRef<SWidget> CreateComplexityButtons();
};
