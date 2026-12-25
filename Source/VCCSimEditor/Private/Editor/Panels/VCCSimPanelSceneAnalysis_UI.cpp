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
#include "Sensors/RGBCamera.h"
#include "Pawns/FlashPawn.h"
#include "Widgets/Input/SButton.h"
#include "Widgets/Input/SNumericEntryBox.h"
#include "Widgets/Layout/SBox.h"
#include "Widgets/SBoxPanel.h"
#include "Widgets/Text/STextBlock.h"

TSharedRef<SWidget> FVCCSimPanelSceneAnalysis::CreateSceneAnalysisPanel()
{
    return FVCCSimUIHelpers::CreateCollapsibleCard(
        TEXT("Scene Analysis"),
        SNew(SVerticalBox)

        // Limited Region toggle + 3D bounds
        + SVerticalBox::Slot().AutoHeight().Padding(FMargin(0.f, 0.f, 0.f, 8.f))
        [
            CreateLimitedRegionControls()
        ]

        // Safe Distance & Height
        + SVerticalBox::Slot().AutoHeight().Padding(FMargin(0.f, 0.f, 0.f, 8.f))
        [
            SNew(SHorizontalBox)
            + SHorizontalBox::Slot().FillWidth(1.f).Padding(FMargin(0.f, 0.f, 4.f, 0.f))
            [
                FVCCSimUIHelpers::CreateNumericFieldFloat(
                    TEXT("Safe Distance"), SafeDistanceSpinBox, SafeDistanceValue, SafeDistance,
                    0.f, 100000.f, 10.f)
            ]
            + SHorizontalBox::Slot().FillWidth(1.f).Padding(FMargin(4.f, 0.f, 0.f, 0.f))
            [
                FVCCSimUIHelpers::CreateNumericFieldFloat(
                    TEXT("Safe Height"), SafeHeightSpinBox, SafeHeightValue, SafeHeight,
                    0.f, 100000.f, 5.f)
            ]
        ]

        + SVerticalBox::Slot().AutoHeight().Padding(FMargin(0.f, 0.f, 0.f, 8.f))
        [
            FVCCSimUIHelpers::CreateSeparator()
        ]

        // Scan & Register
        + SVerticalBox::Slot().AutoHeight().Padding(FMargin(0.f, 0.f, 0.f, 8.f))
        [
            CreateSceneOperationButtons()
        ]

        // Safe Zone
        + SVerticalBox::Slot().AutoHeight().Padding(FMargin(0.f, 0.f, 0.f, 3.f))
        [
            FVCCSimUIHelpers::CreateSectionHeader(TEXT("Safe Zone"))
        ]
        + SVerticalBox::Slot().AutoHeight().Padding(FMargin(0.f, 0.f, 0.f, 8.f))
        [
            CreateSafeZoneButtons()
        ]

        // Coverage
        + SVerticalBox::Slot().AutoHeight().Padding(FMargin(0.f, 0.f, 0.f, 3.f))
        [
            FVCCSimUIHelpers::CreateSectionHeader(TEXT("Coverage"))
        ]
        + SVerticalBox::Slot().AutoHeight().Padding(FMargin(0.f, 0.f, 0.f, 8.f))
        [
            CreateCoverageButtons()
        ]

        // Complexity
        + SVerticalBox::Slot().AutoHeight().Padding(FMargin(0.f, 0.f, 0.f, 3.f))
        [
            FVCCSimUIHelpers::CreateSectionHeader(TEXT("Geometric Complexity"))
        ]
        + SVerticalBox::Slot().AutoHeight()
        [
            CreateComplexityButtons()
        ],
        bSceneAnalysisSectionExpanded,
        FVCCSimUIHelpers::CreateStatusBadge(
            [this]() { return FText::FromString(SceneAnalysisManager.IsValid() ? TEXT("Ready") : TEXT("No Manager")); },
            [this]()
            {
                return SceneAnalysisManager.IsValid()
                    ? FVCCSimUIHelpers::ColorSuccess()
                    : FVCCSimUIHelpers::ColorTextMuted();
            }));
}

TSharedRef<SWidget> FVCCSimPanelSceneAnalysis::CreateLimitedRegionControls()
{
    auto MakeBoundBox = [this](
        TSharedPtr<SNumericEntryBox<float>>& SpinPtr,
        TOptional<float>& ValOpt,
        float& Var) -> TSharedRef<SWidget>
    {
        return FVCCSimUIHelpers::CreateWell(
            SAssignNew(SpinPtr, SNumericEntryBox<float>)
            .AllowSpin(false)
            .MinDesiredValueWidth(40.f)
            .Font(FVCCSimUIHelpers::FontLabel())
            .IsEnabled_Lambda([this]() { return bUseLimited; })
            .Value_Lambda([&ValOpt]() { return ValOpt; })
            .OnValueChanged_Lambda([&ValOpt, &Var](float V) { Var = V; ValOpt = V; }),
            FMargin(3.f, 1.f));
    };

    auto AxisHeader = [](const FString& Axis, const FLinearColor& Color) -> TSharedRef<SWidget>
    {
        return SNew(STextBlock)
            .Text(FText::FromString(Axis))
            .Justification(ETextJustify::Center)
            .Font(FVCCSimUIHelpers::FontSubHeader())
            .ColorAndOpacity(Color);
    };

    auto Row3 = [](const FString& Label, TSharedRef<SWidget> X, TSharedRef<SWidget> Y, TSharedRef<SWidget> Z) -> TSharedRef<SWidget>
    {
        return SNew(SHorizontalBox)
            + SHorizontalBox::Slot().AutoWidth().VAlign(VAlign_Center).Padding(FMargin(0.f, 0.f, 6.f, 0.f))
            [
                SNew(STextBlock)
                .Text(FText::FromString(Label))
                .MinDesiredWidth(26.f)
                .Font(FVCCSimUIHelpers::FontMicroLabel())
                .ColorAndOpacity(FVCCSimUIHelpers::ColorTextSecondary())
            ]
            + SHorizontalBox::Slot().FillWidth(1.f).Padding(FMargin(0.f, 0.f, 3.f, 0.f)) [ X ]
            + SHorizontalBox::Slot().FillWidth(1.f).Padding(FMargin(1.5f, 0.f))          [ Y ]
            + SHorizontalBox::Slot().FillWidth(1.f).Padding(FMargin(3.f, 0.f, 0.f, 0.f)) [ Z ];
    };

    return SNew(SVerticalBox)
        + SVerticalBox::Slot().AutoHeight().Padding(FMargin(0.f, 0.f, 0.f, 6.f))
        [
            SNew(SHorizontalBox)
            + SHorizontalBox::Slot().AutoWidth().VAlign(VAlign_Center)
            [
                FVCCSimUIHelpers::CreateToggleChip(
                    TEXT("Limited Region"),
                    TEXT("Restrict scene scan to the 3D bounding box below"),
                    [this]() { return bUseLimited; },
                    [this]() { OnUseLimitedToggleChanged(bUseLimited ? ECheckBoxState::Unchecked : ECheckBoxState::Checked); })
            ]
        ]
        + SVerticalBox::Slot().AutoHeight().Padding(FMargin(0.f, 0.f, 0.f, 2.f))
        [
            Row3(TEXT(""),
                AxisHeader(TEXT("X"), FVCCSimUIHelpers::ColorDanger()),
                AxisHeader(TEXT("Y"), FVCCSimUIHelpers::ColorSuccess()),
                AxisHeader(TEXT("Z"), FVCCSimUIHelpers::ColorAccent()))
        ]
        + SVerticalBox::Slot().AutoHeight().Padding(FMargin(0.f, 0.f, 0.f, 3.f))
        [
            Row3(TEXT("Min"),
                MakeBoundBox(LimitedMinXSpinBox, LimitedMinXValue, LimitedMinX),
                MakeBoundBox(LimitedMinYSpinBox, LimitedMinYValue, LimitedMinY),
                MakeBoundBox(LimitedMinZSpinBox, LimitedMinZValue, LimitedMinZ))
        ]
        + SVerticalBox::Slot().AutoHeight()
        [
            Row3(TEXT("Max"),
                MakeBoundBox(LimitedMaxXSpinBox, LimitedMaxXValue, LimitedMaxX),
                MakeBoundBox(LimitedMaxYSpinBox, LimitedMaxYValue, LimitedMaxY),
                MakeBoundBox(LimitedMaxZSpinBox, LimitedMaxZValue, LimitedMaxZ))
        ];
}

TSharedRef<SWidget> FVCCSimPanelSceneAnalysis::CreateSceneOperationButtons()
{
    return SNew(SHorizontalBox)
        + SHorizontalBox::Slot().FillWidth(1.f).Padding(FMargin(0.f, 0.f, 4.f, 0.f))
        [
            FVCCSimUIHelpers::CreateActionButton(
                TEXT("Scan Scene"),
                FVCCSimUIHelpers::GetSuccessButtonStyle(),
                [this]() -> FReply
                {
                    if (SceneAnalysisManager.IsValid())
                    {
                        if (bUseLimited)
                        {
                            SceneAnalysisManager->ScanSceneRegion3D(
                                LimitedMinX, LimitedMaxX,
                                LimitedMinY, LimitedMaxY,
                                LimitedMinZ, LimitedMaxZ);
                        }
                        else
                        {
                            SceneAnalysisManager->ScanScene();
                        }
                        bNeedScan = false;
                    }
                    return FReply::Handled();
                },
                [this]() { return SceneAnalysisManager.IsValid(); })
        ]
        + SHorizontalBox::Slot().FillWidth(1.f).Padding(FMargin(4.f, 0.f, 0.f, 0.f))
        [
            FVCCSimUIHelpers::CreateActionButton(
                TEXT("Register Camera"),
                FVCCSimUIHelpers::GetSecondaryButtonStyle(),
                [this]() -> FReply
                {
                    if (SceneAnalysisManager.IsValid())
                    {
                        URGBCameraComponent* Camera = nullptr;
                        if (TSharedPtr<FVCCSimPanelSelection> SM = SelectionManager.Pin())
                        {
                            if (SM->GetSelectedFlashPawn().IsValid())
                            {
                                Camera = SM->GetSelectedFlashPawn()->GetComponentByClass<URGBCameraComponent>();
                            }
                        }
                        if (Camera)
                        {
                            Camera->CameraName = TEXT("CoverageCamera");
                            Camera->ComputeIntrinsics();
                            SceneAnalysisManager->RegisterCamera(Camera);
                        }
                        bInitCoverage = false;
                    }
                    return FReply::Handled();
                },
                [this]()
                {
                    TSharedPtr<FVCCSimPanelSelection> SM = SelectionManager.Pin();
                    return SceneAnalysisManager.IsValid() && SM.IsValid() && SM->GetSelectedFlashPawn().IsValid();
                })
        ];
}

TSharedRef<SWidget> FVCCSimPanelSceneAnalysis::CreateSafeZoneButtons()
{
    return SNew(SHorizontalBox)
        + SHorizontalBox::Slot().FillWidth(1.f).Padding(FMargin(0.f, 0.f, 3.f, 0.f))
        [
            FVCCSimUIHelpers::CreateActionButton(
                TEXT("Generate"),
                FVCCSimUIHelpers::GetSecondaryButtonStyle(),
                [this]() -> FReply
                {
                    if (SceneAnalysisManager.IsValid())
                    {
                        SceneAnalysisManager->InterfaceGenerateSafeZone(SafeDistance);
                        bGenSafeZone = false;
                    }
                    return FReply::Handled();
                },
                [this]() { return SceneAnalysisManager.IsValid() && !bNeedScan; },
                TEXT("Generate safe zone volume"), FMargin(6.f, 4.f))
        ]
        + SHorizontalBox::Slot().FillWidth(1.f).Padding(FMargin(1.5f, 0.f))
        [
            FVCCSimUIHelpers::CreateDynamicButton(
                [this]() { return FText::FromString(bSafeZoneVisualized ? TEXT("Hide") : TEXT("Show")); },
                bSafeZoneVisualized ? FVCCSimUIHelpers::GetDangerButtonStyle() : FVCCSimUIHelpers::GetPrimaryButtonStyle(),
                [this]() { return OnToggleSafeZoneVisualizationClicked(); },
                [this]() { return SceneAnalysisManager.IsValid() && !bGenSafeZone; },
                TEXT("Toggle safe zone visualization"), FMargin(6.f, 4.f),
                &VisualizeSafeZoneButton)
        ]
        + SHorizontalBox::Slot().FillWidth(0.8f).Padding(FMargin(3.f, 0.f, 0.f, 0.f))
        [
            FVCCSimUIHelpers::CreateActionButton(
                TEXT("Clear"),
                FVCCSimUIHelpers::GetSecondaryButtonStyle(),
                [this]() -> FReply
                {
                    if (SceneAnalysisManager.IsValid())
                    {
                        SceneAnalysisManager->InterfaceClearSafeZoneVisualization();
                        bGenSafeZone = true;
                        bSafeZoneVisualized = false;
                        if (VisualizeSafeZoneButton.IsValid())
                            VisualizeSafeZoneButton->SetButtonStyle(&FVCCSimUIHelpers::GetPrimaryButtonStyle());
                    }
                    return FReply::Handled();
                },
                [this]() { return SceneAnalysisManager.IsValid() && !bGenSafeZone; },
                TEXT("Clear safe zone visualization"), FMargin(6.f, 4.f))
        ];
}

TSharedRef<SWidget> FVCCSimPanelSceneAnalysis::CreateCoverageButtons()
{
    return SNew(SHorizontalBox)
        + SHorizontalBox::Slot().FillWidth(1.f).Padding(FMargin(0.f, 0.f, 3.f, 0.f))
        [
            FVCCSimUIHelpers::CreateActionButton(
                TEXT("Generate"),
                FVCCSimUIHelpers::GetSecondaryButtonStyle(),
                [this]() -> FReply
                {
                    if (SceneAnalysisManager.IsValid())
                    {
                        SceneAnalysisManager->InterfaceUpdateCoverageGrid();
                        bGenCoverage = false;
                    }
                    return FReply::Handled();
                },
                [this]() { return SceneAnalysisManager.IsValid() && !bInitCoverage && !bNeedScan; },
                TEXT("Update coverage grid"), FMargin(6.f, 4.f))
        ]
        + SHorizontalBox::Slot().FillWidth(1.f).Padding(FMargin(1.5f, 0.f))
        [
            FVCCSimUIHelpers::CreateDynamicButton(
                [this]() { return FText::FromString(bCoverageVisualized ? TEXT("Hide") : TEXT("Show")); },
                bCoverageVisualized ? FVCCSimUIHelpers::GetDangerButtonStyle() : FVCCSimUIHelpers::GetPrimaryButtonStyle(),
                [this]() { return OnToggleCoverageVisualizationClicked(); },
                [this]() { return SceneAnalysisManager.IsValid() && !bGenCoverage && !bInitCoverage; },
                TEXT("Toggle coverage visualization"), FMargin(6.f, 4.f),
                &VisualizeCoverageButton)
        ]
        + SHorizontalBox::Slot().FillWidth(0.8f).Padding(FMargin(3.f, 0.f, 0.f, 0.f))
        [
            FVCCSimUIHelpers::CreateActionButton(
                TEXT("Clear"),
                FVCCSimUIHelpers::GetSecondaryButtonStyle(),
                [this]() -> FReply
                {
                    if (SceneAnalysisManager.IsValid())
                    {
                        SceneAnalysisManager->InterfaceClearCoverageVisualization();
                        bGenCoverage = true;
                        bCoverageVisualized = false;
                        if (VisualizeCoverageButton.IsValid())
                            VisualizeCoverageButton->SetButtonStyle(&FVCCSimUIHelpers::GetPrimaryButtonStyle());
                    }
                    return FReply::Handled();
                },
                [this]() { return SceneAnalysisManager.IsValid() && !bGenCoverage && !bInitCoverage; },
                TEXT("Clear coverage visualization"), FMargin(6.f, 4.f))
        ];
}

TSharedRef<SWidget> FVCCSimPanelSceneAnalysis::CreateComplexityButtons()
{
    return SNew(SHorizontalBox)
        + SHorizontalBox::Slot().FillWidth(1.f).Padding(FMargin(0.f, 0.f, 3.f, 0.f))
        [
            FVCCSimUIHelpers::CreateActionButton(
                TEXT("Analyze"),
                FVCCSimUIHelpers::GetSecondaryButtonStyle(),
                [this]() -> FReply
                {
                    if (SceneAnalysisManager.IsValid())
                    {
                        SceneAnalysisManager->InterfaceAnalyzeGeometricComplexity();
                        bAnalyzeComplexity = false;
                    }
                    return FReply::Handled();
                },
                [this]() { return SceneAnalysisManager.IsValid() && !bNeedScan; },
                TEXT("Analyze scene geometric complexity"), FMargin(6.f, 4.f))
        ]
        + SHorizontalBox::Slot().FillWidth(1.f).Padding(FMargin(1.5f, 0.f))
        [
            FVCCSimUIHelpers::CreateDynamicButton(
                [this]() { return FText::FromString(bComplexityVisualized ? TEXT("Hide") : TEXT("Show")); },
                bComplexityVisualized ? FVCCSimUIHelpers::GetDangerButtonStyle() : FVCCSimUIHelpers::GetPrimaryButtonStyle(),
                [this]() { return OnToggleComplexityVisualizationClicked(); },
                [this]() { return SceneAnalysisManager.IsValid() && !bAnalyzeComplexity; },
                TEXT("Toggle complexity visualization"), FMargin(6.f, 4.f),
                &VisualizeComplexityButton)
        ]
        + SHorizontalBox::Slot().FillWidth(0.8f).Padding(FMargin(3.f, 0.f, 0.f, 0.f))
        [
            FVCCSimUIHelpers::CreateActionButton(
                TEXT("Clear"),
                FVCCSimUIHelpers::GetSecondaryButtonStyle(),
                [this]() -> FReply
                {
                    if (SceneAnalysisManager.IsValid())
                    {
                        SceneAnalysisManager->InterfaceClearComplexityVisualization();
                        bAnalyzeComplexity = true;
                        bComplexityVisualized = false;
                        if (VisualizeComplexityButton.IsValid())
                            VisualizeComplexityButton->SetButtonStyle(&FVCCSimUIHelpers::GetPrimaryButtonStyle());
                    }
                    return FReply::Handled();
                },
                [this]() { return SceneAnalysisManager.IsValid() && !bAnalyzeComplexity; },
                TEXT("Clear complexity visualization"), FMargin(6.f, 4.f))
        ];
}
