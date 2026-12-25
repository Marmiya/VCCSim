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
#include "Widgets/Docking/SDockTab.h"
#include "Widgets/SCompoundWidget.h"

class FVCCSimPanelPointCloud;
class FVCCSimPanelSelection;
class FVCCSimPanelPathImageCapture;
class FVCCSimPanelSceneAnalysis;

class VCCSIMEDITOR_API SVCCSimPanel final : public SCompoundWidget
{
public:
    SLATE_BEGIN_ARGS(SVCCSimPanel) {}
    SLATE_END_ARGS()

    ~SVCCSimPanel();

    void Construct(const FArguments& InArgs);
    void OnSelectionChanged(UObject* Object);

    void SavePanelState();
    void LoadPanelState();

private:
    EActiveTimerReturnType AutoSavePanelState(double InCurrentTime, float InDeltaTime);
    void OnMapOpened(const FString& Filename, bool bAsTemplate);

    void LoadLogoImages();
    void CreateMainLayout();

    TSharedRef<SWidget> CreateHeaderBar();
    TSharedRef<SWidget> CreateStatusStrip();
    TSharedRef<SWidget> CreateSegmentedNavBar();
    TSharedRef<SWidget> CreateNavTabButton(int32 TabIdx, const FString& Label, const FString& ToolTip);
    TSharedRef<SWidget> WrapInScrollTab(TSharedRef<SWidget> Content);

    void UpdateSubPanelsFromState();
    void GatherSubPanelStates();

    TSharedPtr<FSlateDynamicImageBrush> VCCLogoBrush;

    TSharedPtr<FVCCSimPanelPointCloud> PointCloudManager;
    TSharedPtr<FVCCSimPanelSelection> SelectionManager;
    TSharedPtr<FVCCSimPanelPathImageCapture> PathImageCaptureManager;
    TSharedPtr<FVCCSimPanelSceneAnalysis> SceneAnalysisManager;

    FDelegateHandle MapOpenedHandle;
    int32 ActiveTabIndex = 0;
};

namespace FVCCSimPanelFactory
{
    extern const FName TabId;
    void RegisterTabSpawner(FTabManager& TabManager);
}
