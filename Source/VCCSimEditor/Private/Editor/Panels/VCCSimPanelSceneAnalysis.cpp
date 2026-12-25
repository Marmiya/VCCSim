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

#include "Editor/Panels/VCCSimPanelSceneAnalysis.h"
#include "Editor/Panels/VCCSimPanelSelection.h"
#include "Utils/VCCSimUIHelpers.h"
#include "Simulation/SceneAnalysisManager.h"
#include "Utils/ConfigParser.h"
#include "Widgets/Input/SButton.h"
#include "Engine/World.h"
#include "Editor.h"
#include "EngineUtils.h"

FVCCSimPanelSceneAnalysis::~FVCCSimPanelSceneAnalysis()
{
    Cleanup();
}

void FVCCSimPanelSceneAnalysis::Initialize(TSharedPtr<FVCCSimPanelSelection> InSelectionManager)
{
    SelectionManager = InSelectionManager;
    InitializeSceneAnalysisManager();
}

void FVCCSimPanelSceneAnalysis::Cleanup()
{
    if (SceneAnalysisManager.IsValid())
    {
        if (bSafeZoneVisualized) SceneAnalysisManager->InterfaceClearSafeZoneVisualization();
        if (bCoverageVisualized) SceneAnalysisManager->InterfaceClearCoverageVisualization();
        if (bComplexityVisualized) SceneAnalysisManager->InterfaceClearComplexityVisualization();
    }
    ResetWorkflowState();
    VisualizeSafeZoneButton.Reset();
    VisualizeCoverageButton.Reset();
    VisualizeComplexityButton.Reset();
    SceneAnalysisManager.Reset();
    SelectionManager.Reset();
}

void FVCCSimPanelSceneAnalysis::OnMapChanged()
{
    SceneAnalysisManager.Reset();
    ResetWorkflowState();
    InitializeSceneAnalysisManager();
}

void FVCCSimPanelSceneAnalysis::ResetWorkflowState()
{
    bNeedScan = true;
    bGenSafeZone = true;
    bSafeZoneVisualized = false;
    bInitCoverage = true;
    bGenCoverage = true;
    bCoverageVisualized = false;
    bAnalyzeComplexity = true;
    bComplexityVisualized = false;

    if (VisualizeSafeZoneButton.IsValid())
        VisualizeSafeZoneButton->SetButtonStyle(&FVCCSimUIHelpers::GetPrimaryButtonStyle());
    if (VisualizeCoverageButton.IsValid())
        VisualizeCoverageButton->SetButtonStyle(&FVCCSimUIHelpers::GetPrimaryButtonStyle());
    if (VisualizeComplexityButton.IsValid())
        VisualizeComplexityButton->SetButtonStyle(&FVCCSimUIHelpers::GetPrimaryButtonStyle());
}

void FVCCSimPanelSceneAnalysis::InitializeSceneAnalysisManager()
{
    UWorld* World = GEditor ? GEditor->GetEditorWorldContext().World() : nullptr;
    if (!World) return;

    for (TActorIterator<ASceneAnalysisManager> It(World); It; ++It)
    {
        ASceneAnalysisManager* Candidate = *It;
        if (Candidate && IsValid(Candidate))
        {
            SceneAnalysisManager = Candidate;
            SceneAnalysisManager->Initialize(World,
                GetVCCSimOutputRoot() / TEXT("VCCSimCaptures"));
            SceneAnalysisManager->InterfaceInitializeSafeZoneVisualization();
            SceneAnalysisManager->InterfaceInitializeCoverageVisualization();
            SceneAnalysisManager->InterfaceInitializeComplexityVisualization();
            break;
        }
    }
}

void FVCCSimPanelSceneAnalysis::OnUseLimitedToggleChanged(ECheckBoxState NewState)
{
    bUseLimited = (NewState == ECheckBoxState::Checked);
}

FReply FVCCSimPanelSceneAnalysis::OnToggleSafeZoneVisualizationClicked()
{
    if (!SceneAnalysisManager.IsValid())
    {
        return FReply::Handled();
    }

    bSafeZoneVisualized = !bSafeZoneVisualized;
    SceneAnalysisManager->InterfaceVisualizeSafeZone(bSafeZoneVisualized);

    if (VisualizeSafeZoneButton.IsValid())
    {
        VisualizeSafeZoneButton->SetButtonStyle(bSafeZoneVisualized ?
            &FVCCSimUIHelpers::GetDangerButtonStyle() :
            &FVCCSimUIHelpers::GetPrimaryButtonStyle());
    }

    return FReply::Handled();
}

FReply FVCCSimPanelSceneAnalysis::OnToggleCoverageVisualizationClicked()
{
    if (!SceneAnalysisManager.IsValid())
    {
        return FReply::Handled();
    }

    bCoverageVisualized = !bCoverageVisualized;
    SceneAnalysisManager->InterfaceVisualizeCoverage(bCoverageVisualized);

    if (VisualizeCoverageButton.IsValid())
    {
        VisualizeCoverageButton->SetButtonStyle(bCoverageVisualized ?
            &FVCCSimUIHelpers::GetDangerButtonStyle() :
            &FVCCSimUIHelpers::GetPrimaryButtonStyle());
    }

    return FReply::Handled();
}

FReply FVCCSimPanelSceneAnalysis::OnToggleComplexityVisualizationClicked()
{
    if (!SceneAnalysisManager.IsValid())
    {
        return FReply::Handled();
    }

    bComplexityVisualized = !bComplexityVisualized;
    SceneAnalysisManager->InterfaceVisualizeComplexity(bComplexityVisualized);

    if (VisualizeComplexityButton.IsValid())
    {
        VisualizeComplexityButton->SetButtonStyle(bComplexityVisualized ?
            &FVCCSimUIHelpers::GetDangerButtonStyle() :
            &FVCCSimUIHelpers::GetPrimaryButtonStyle());
    }

    return FReply::Handled();
}
