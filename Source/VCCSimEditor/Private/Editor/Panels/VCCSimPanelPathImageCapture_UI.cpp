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

#include "Editor/Panels/VCCSimPanelPathImageCapture.h"
#include "Editor/Panels/VCCSimPanelSelection.h"
#include "Utils/VCCSimUIHelpers.h"
#include "Pawns/FlashPawn.h"
#include "Editor.h"
#include "Widgets/Input/SButton.h"
#include "Widgets/Input/SCheckBox.h"
#include "Widgets/Input/SComboBox.h"
#include "Widgets/Input/SEditableTextBox.h"
#include "Widgets/Input/SNumericEntryBox.h"
#include "Widgets/Layout/SBorder.h"
#include "Widgets/Layout/SBox.h"
#include "Widgets/Layout/SWrapBox.h"
#include "Widgets/SBoxPanel.h"
#include "Widgets/Text/STextBlock.h"

// ============================================================================
// CAPTURE TAB ROOT
// ============================================================================

TSharedRef<SWidget> FVCCSimPanelPathImageCapture::CreatePathImageCapturePanel()
{
    return SNew(SVerticalBox)

        // Card 1: Path Generation
        + SVerticalBox::Slot()
        .AutoHeight()
        .Padding(FMargin(0.f, 0.f, 0.f, 8.f))
        [
            FVCCSimUIHelpers::CreateCollapsibleCard(
                TEXT("Path Generation"),
                CreatePathConfigSection(),
                bPathGenSectionExpanded,
                FVCCSimUIHelpers::CreateStatusBadge(
                    [this]()
                    {
                        AFlashPawn* Pawn = SelectionManager.IsValid()
                            ? SelectionManager.Pin()->GetSelectedFlashPawn().Get() : nullptr;
                        const int32 N = Pawn ? Pawn->GetPoseCount() : 0;
                        return N > 0
                            ? FText::FromString(FString::Printf(TEXT("%d poses"), N))
                            : FText::FromString(TEXT("No path"));
                    },
                    [this]()
                    {
                        AFlashPawn* Pawn = SelectionManager.IsValid()
                            ? SelectionManager.Pin()->GetSelectedFlashPawn().Get() : nullptr;
                        return (Pawn && Pawn->GetPoseCount() > 0)
                            ? FVCCSimUIHelpers::ColorSuccess()
                            : FVCCSimUIHelpers::ColorTextMuted();
                    }))
        ]

        // Card 2: Pose Preview & Quick Capture
        + SVerticalBox::Slot()
        .AutoHeight()
        .Padding(FMargin(0.f, 0.f, 0.f, 8.f))
        [
            FVCCSimUIHelpers::CreateCollapsibleCard(
                TEXT("Pose Preview & Quick Capture"),
                CreateImageCaptureSection(),
                bPosePreviewSectionExpanded,
                FVCCSimUIHelpers::CreateStatusBadge(
                    [this]()
                    {
                        AFlashPawn* Pawn = SelectionManager.IsValid()
                            ? SelectionManager.Pin()->GetSelectedFlashPawn().Get() : nullptr;
                        const int32 Total = Pawn ? Pawn->GetPoseCount() : 0;
                        if (Total <= 0) return FText::FromString(TEXT("Idle"));
                        const int32 Cur = FMath::Clamp(Pawn->GetCurrentIndex() + 1, 1, Total);
                        return FText::FromString(FString::Printf(TEXT("%d / %d"), Cur, Total));
                    },
                    [this]()
                    {
                        return bAutoCaptureInProgress
                            ? FVCCSimUIHelpers::ColorAccent()
                            : FVCCSimUIHelpers::ColorTextSecondary();
                    }))
        ]

        // Card 3: Lighting Schedule & Sun Position Calculator
        + SVerticalBox::Slot()
        .AutoHeight()
        .Padding(FMargin(0.f, 0.f, 0.f, 8.f))
        [
            CreateLightingScheduleSection()
        ]

        // Card 4: Dataset Output & Capture
        + SVerticalBox::Slot()
        .AutoHeight()
        [
            FVCCSimUIHelpers::CreateCard(
                TEXT("Dataset Output & Capture"),
                SNew(SVerticalBox)
                + SVerticalBox::Slot().AutoHeight().Padding(FMargin(0.f, 0.f, 0.f, 8.f))
                [
                    CreateDatasetConfigSection()
                ]
                + SVerticalBox::Slot().AutoHeight().Padding(FMargin(0.f, 0.f, 0.f, 8.f))
                [
                    FVCCSimUIHelpers::CreateSeparator()
                ]
                + SVerticalBox::Slot().AutoHeight()
                [
                    CreateDatasetCaptureSection()
                ])
        ];
}

// ============================================================================
// PATH GENERATION
// ============================================================================

TSharedRef<SWidget> FVCCSimPanelPathImageCapture::CreatePathConfigSection()
{
    auto TwoCol = [](TSharedRef<SWidget> Left, TSharedRef<SWidget> Right) -> TSharedRef<SWidget>
    {
        return SNew(SHorizontalBox)
            + SHorizontalBox::Slot().FillWidth(1.f).Padding(FMargin(0.f, 0.f, 4.f, 0.f)) [ Left ]
            + SHorizontalBox::Slot().FillWidth(1.f).Padding(FMargin(4.f, 0.f, 0.f, 0.f)) [ Right ];
    };

    return SNew(SVerticalBox)

        // Pass mode toggle chips
        + SVerticalBox::Slot()
        .AutoHeight()
        .Padding(FMargin(0.f, 0.f, 0.f, 8.f))
        [
            SNew(SWrapBox)
            .UseAllottedSize(true)
            .InnerSlotPadding(FVector2D(5.f, 5.f))

            + SWrapBox::Slot()
            [
                FVCCSimUIHelpers::CreateToggleChip(
                    TEXT("Survey"),
                    TEXT("Generate top-down / oblique zigzag survey pass. Off = skip zigzag survey completely."),
                    [this]() { return bOrbitIncludeSurvey; },
                    [this]() { bOrbitIncludeSurvey = !bOrbitIncludeSurvey; SaveToConfigManager(); })
            ]
            + SWrapBox::Slot()
            [
                FVCCSimUIHelpers::CreateToggleChip(
                    TEXT("Oblique 5-Lens"),
                    TEXT("5-lens oblique survey: nadir + 4 passes tilted toward N/S/E/W (~5x survey poses)."),
                    [this]() { return bOrbitIncludeOblique; },
                    [this]() { bOrbitIncludeOblique = !bOrbitIncludeOblique; SaveToConfigManager(); },
                    [this]() { return bOrbitIncludeSurvey; })
            ]
            + SWrapBox::Slot()
            [
                FVCCSimUIHelpers::CreateToggleChip(
                    TEXT("Side Orbit"),
                    TEXT("Generate per-building facade orbit rings around detected buildings."),
                    [this]() { return bOrbitSideOrbit; },
                    [this]() { bOrbitSideOrbit = !bOrbitSideOrbit; SaveToConfigManager(); })
            ]
        ]

        // Survey Scope selector
        + SVerticalBox::Slot()
        .AutoHeight()
        .Padding(FMargin(0.f, 0.f, 0.f, 8.f))
        [
            FVCCSimUIHelpers::CreateLabeledField(
                TEXT("Survey Scope"),
                SAssignNew(SurveyScopeComboBox, SComboBox<TSharedPtr<FString>>)
                .OptionsSource(&SurveyScopeOptions)
                .InitiallySelectedItem(SurveyScopeOptions.IsValidIndex(OrbitSurveyScope) ? SurveyScopeOptions[OrbitSurveyScope] : nullptr)
                .IsEnabled_Lambda([this]() { return bOrbitIncludeSurvey; })
                .ToolTipText(FText::FromString(TEXT(
                    "Controls how the zigzag survey treats ground actors in open scenes:\n"
                    "- All Targets: sweep every enabled target actor (including ground).\n"
                    "- Skip Ground: skip open ground (auto-detected + manual Ground Actors); keep poses viewing non-ground targets + Buffer.\n"
                    "- Buildings Only: only keep poses viewing detected buildings + Buffer (also skips scattered lawn props).")))
                .OnGenerateWidget_Lambda([](TSharedPtr<FString> Item)
                {
                    return SNew(STextBlock)
                        .Text(FText::FromString(Item.IsValid() ? *Item : FString()))
                        .Font(FVCCSimUIHelpers::FontLabel());
                })
                .OnSelectionChanged_Lambda([this](TSharedPtr<FString> Selected, ESelectInfo::Type)
                {
                    const int32 Idx = SurveyScopeOptions.IndexOfByKey(Selected);
                    if (Idx != INDEX_NONE && OrbitSurveyScope != Idx)
                    {
                        OrbitSurveyScope = Idx;
                        SaveToConfigManager();
                    }
                })
                [
                    SNew(STextBlock)
                    .Text_Lambda([this]()
                    {
                        return SurveyScopeOptions.IsValidIndex(OrbitSurveyScope)
                            ? FText::FromString(*SurveyScopeOptions[OrbitSurveyScope])
                            : FText::FromString(TEXT("All Targets"));
                    })
                    .Font(FVCCSimUIHelpers::FontLabel())
                ],
                TEXT("Open-scene ground filtering strategy for the zigzag survey"),
                [this]() { return bOrbitIncludeSurvey; })
        ]

        // 5 Clean 2-column parameter rows
        + SVerticalBox::Slot().AutoHeight().Padding(FMargin(0.f, 0.f, 0.f, 6.f))
        [
            TwoCol(
                FVCCSimUIHelpers::CreateNumericFieldFloat(
                    TEXT("Margin (cm)"), OrbitMargin, 50.f, 50000.f, 50.f, true, FString(),
                    [this](float) { SaveToConfigManager(); }),
                FVCCSimUIHelpers::CreateNumericFieldFloat(
                    TEXT("Start Height (cm)"), OrbitStartHeight, 0.f, 50000.f, 50.f, true, FString(),
                    [this](float) { SaveToConfigManager(); }))
        ]
        + SVerticalBox::Slot().AutoHeight().Padding(FMargin(0.f, 0.f, 0.f, 6.f))
        [
            TwoCol(
                FVCCSimUIHelpers::CreateNumericFieldFloat(
                    TEXT("H-FOV (deg)"), OrbitCameraHFOV, 5.f, 160.f, 5.f, true, FString(),
                    [this](float) { SaveToConfigManager(); }),
                FVCCSimUIHelpers::CreateNumericFieldInt(
                    TEXT("Oblique Rings"), OrbitObliqueRings, 0, 8, 1, true, FString(),
                    [this](int32) { SaveToConfigManager(); }))
        ]
        + SVerticalBox::Slot().AutoHeight().Padding(FMargin(0.f, 0.f, 0.f, 6.f))
        [
            TwoCol(
                FVCCSimUIHelpers::CreateNumericFieldFloat(
                    TEXT("H-Overlap"), OrbitHOverlap, 0.f, 0.95f, 0.05f, true, FString(),
                    [this](float) { SaveToConfigManager(); }),
                FVCCSimUIHelpers::CreateNumericFieldFloat(
                    TEXT("V-Overlap"), OrbitVOverlap, 0.f, 0.95f, 0.05f, true, FString(),
                    [this](float) { SaveToConfigManager(); }))
        ]
        + SVerticalBox::Slot().AutoHeight().Padding(FMargin(0.f, 0.f, 0.f, 6.f))
        [
            TwoCol(
                FVCCSimUIHelpers::CreateNumericFieldFloat(
                    TEXT("Survey Overlap"), OrbitSurveyOverlap, 0.f, 0.95f, 0.05f, true, FString(),
                    [this](float) { SaveToConfigManager(); }),
                FVCCSimUIHelpers::CreateNumericFieldFloat(
                    TEXT("Nadir Alt (cm)"), OrbitNadirAlt, 100.f, 50000.f, 100.f, true, FString(),
                    [this](float) { SaveToConfigManager(); }))
        ]
        + SVerticalBox::Slot().AutoHeight().Padding(FMargin(0.f, 0.f, 0.f, 8.f))
        [
            TwoCol(
                FVCCSimUIHelpers::CreateNumericFieldFloat(
                    TEXT("Tilt (deg)"), OrbitNadirTiltAngle, 0.f, 85.f, 1.f, true, FString(),
                    [this](float) { SaveToConfigManager(); }),
                FVCCSimUIHelpers::CreateLabeledField(
                    TEXT("Ground Buffer (m)"),
                    FVCCSimUIHelpers::CreateWell(
                        SNew(SNumericEntryBox<float>)
                        .MinDesiredValueWidth(40.f)
                        .Font(FVCCSimUIHelpers::FontLabel())
                        .IsEnabled_Lambda([this]() { return bOrbitIncludeSurvey && OrbitSurveyScope != 0; })
                        .ToolTipText(FText::FromString(TEXT(
                            "Extra horizontal ground skirt (meters) retained around non-ground targets / buildings when "
                            "Survey Scope is Skip Ground or Buildings Only.")))
                        .Value_Lambda([this]() { return TOptional<float>(OrbitSurveyBuffer / 100.f); })
                        .MinValue(0.f).MaxValue(500.f).Delta(1.f).AllowSpin(true)
                        .OnValueChanged_Lambda([this](float ValMeters)
                        {
                            OrbitSurveyBuffer = FMath::Max(0.f, ValMeters) * 100.f;
                        })
                        .OnValueCommitted_Lambda([this](float ValMeters, ETextCommit::Type)
                        {
                            OrbitSurveyBuffer = FMath::Max(0.f, ValMeters) * 100.f;
                            SaveToConfigManager();
                        }),
                        FMargin(3.f, 1.f)),
                    TEXT("Horizontal ground buffer (meters) around focus targets"),
                    [this]() { return bOrbitIncludeSurvey && OrbitSurveyScope != 0; }))
        ]

        + SVerticalBox::Slot().AutoHeight().Padding(FMargin(0.f, 0.f, 0.f, 8.f))
        [
            FVCCSimUIHelpers::CreateSeparator()
        ]

        // Primary path actions (Generate + Show/Hide)
        + SVerticalBox::Slot().AutoHeight().Padding(FMargin(0.f, 0.f, 0.f, 5.f))
        [
            CreatePoseActionButtons()
        ]

        // Secondary file actions (Load + Save)
        + SVerticalBox::Slot().AutoHeight()
        [
            CreatePoseFileButtons()
        ];
}

TSharedRef<SWidget> FVCCSimPanelPathImageCapture::CreatePoseActionButtons()
{
    return SNew(SHorizontalBox)
        + SHorizontalBox::Slot().FillWidth(1.f).Padding(FMargin(0.f, 0.f, 4.f, 0.f))
        [
            FVCCSimUIHelpers::CreateActionButton(
                TEXT("Generate Poses"),
                FVCCSimUIHelpers::GetSuccessButtonStyle(),
                [this]() { return OnGeneratePosesClicked(); },
                [this]()
                {
                    return !bGenerationInProgress
                        && !bAutoCaptureInProgress
                        && !bDatasetCaptureInProgress
                        && SelectionManager.IsValid()
                        && SelectionManager.Pin()->GetSelectedFlashPawn().IsValid()
                        && SelectionManager.Pin()->HasEnabledTargetActors();
                },
                TEXT("Generate survey and/or orbit poses using the Target Actors configured in the Setup tab"))
        ]
        + SHorizontalBox::Slot().FillWidth(1.f).Padding(FMargin(4.f, 0.f, 0.f, 0.f))
        [
            FVCCSimUIHelpers::CreateDynamicButton(
                [this]() { return FText::FromString(bPathVisualized ? TEXT("Hide Path") : TEXT("Show Path")); },
                bPathVisualized ? FVCCSimUIHelpers::GetDangerButtonStyle() : FVCCSimUIHelpers::GetPrimaryButtonStyle(),
                [this]() { return OnTogglePathVisualizationClicked(); },
                [this]()
                {
                    return SelectionManager.IsValid()
                        && SelectionManager.Pin()->GetSelectedFlashPawn().IsValid()
                        && SelectionManager.Pin()->GetSelectedFlashPawn()->GetPoseCount() > 0;
                },
                TEXT("Toggle 3D camera frustum / path visualization in the viewport"),
                FMargin(10.f, 5.f),
                &VisualizePathButton)
        ];
}

TSharedRef<SWidget> FVCCSimPanelPathImageCapture::CreatePoseFileButtons()
{
    return SNew(SHorizontalBox)
        + SHorizontalBox::Slot().FillWidth(1.f).Padding(FMargin(0.f, 0.f, 4.f, 0.f))
        [
            FVCCSimUIHelpers::CreateActionButton(
                TEXT("Load Poses"),
                FVCCSimUIHelpers::GetSecondaryButtonStyle(),
                [this]() { return OnLoadPoseClicked(); },
                [this]()
                {
                    return !bAutoCaptureInProgress
                        && !bDatasetCaptureInProgress
                        && SelectionManager.IsValid()
                        && SelectionManager.Pin()->GetSelectedFlashPawn().IsValid();
                },
                TEXT("Load a predefined camera pose file onto the FlashPawn"),
                FMargin(8.f, 4.f))
        ]
        + SHorizontalBox::Slot().FillWidth(1.f).Padding(FMargin(4.f, 0.f, 0.f, 0.f))
        [
            FVCCSimUIHelpers::CreateActionButton(
                TEXT("Save Poses"),
                FVCCSimUIHelpers::GetSecondaryButtonStyle(),
                [this]() { return OnSavePoseClicked(); },
                [this]()
                {
                    return SelectionManager.IsValid()
                        && SelectionManager.Pin()->GetSelectedFlashPawn().IsValid()
                        && SelectionManager.Pin()->GetSelectedFlashPawn()->GetPoseCount() > 0;
                },
                TEXT("Save the currently generated poses to disk"),
                FMargin(8.f, 4.f))
        ];
}

// ============================================================================
// POSE PREVIEW & QUICK CAPTURE
// ============================================================================

TSharedRef<SWidget> FVCCSimPanelPathImageCapture::CreateImageCaptureSection()
{
    return SNew(SVerticalBox)

        + SVerticalBox::Slot()
        .AutoHeight()
        .Padding(FMargin(0.f, 0.f, 0.f, 8.f))
        [
            SNew(SHorizontalBox)
            + SHorizontalBox::Slot().FillWidth(1.f).Padding(FMargin(0.f, 0.f, 4.f, 0.f))
            [
                FVCCSimUIHelpers::CreateNumericFieldFloat(
                    TEXT("Tick Interval (s)"), CaptureTickInterval,
                    0.05f, 5.f, 0.05f, true,
                    TEXT("Interval between capture ticks during auto/dataset capture. Takes effect immediately."),
                    [this](float)
                    {
                        SaveToConfigManager();
                        if (bAutoCaptureInProgress && GEditor)
                        {
                            TWeakPtr<FVCCSimPanelPathImageCapture> WeakSelf = AsShared();
                            GEditor->GetTimerManager()->SetTimer(
                                AutoCaptureTimerHandle,
                                FTimerDelegate::CreateLambda([WeakSelf]()
                                {
                                    if (TSharedPtr<FVCCSimPanelPathImageCapture> Self = WeakSelf.Pin())
                                    {
                                        Self->TickCaptureSession();
                                    }
                                }),
                                CaptureTickInterval,
                                true);
                        }
                    })
            ]
            + SHorizontalBox::Slot().FillWidth(1.f).Padding(FMargin(4.f, 0.f, 0.f, 0.f))
            [
                FVCCSimUIHelpers::CreateNumericFieldInt(
                    TEXT("Warmup Frames"), PoseWarmupFrames,
                    1, 30, 1, true,
                    TEXT("Throwaway frames rendered at each pose before capture so occlusion culling & Lumen converge."),
                    [this](int32) { SaveToConfigManager(); })
            ]
        ]

        + SVerticalBox::Slot()
        .AutoHeight()
        .Padding(FMargin(0.f, 0.f, 0.f, 5.f))
        [
            CreateMovementButtons()
        ]

        + SVerticalBox::Slot()
        .AutoHeight()
        [
            CreateCaptureButtons()
        ];
}

TSharedRef<SWidget> FVCCSimPanelPathImageCapture::CreateMovementButtons()
{
    return SNew(SHorizontalBox)
        + SHorizontalBox::Slot().FillWidth(1.f).Padding(FMargin(0.f, 0.f, 4.f, 0.f))
        [
            FVCCSimUIHelpers::CreateActionButton(
                TEXT("◀ Prev Pose"),
                FVCCSimUIHelpers::GetSecondaryButtonStyle(),
                [this]() -> FReply
                {
                    if (SelectionManager.IsValid() && SelectionManager.Pin()->GetSelectedFlashPawn().IsValid())
                    {
                        AFlashPawn* Pawn = SelectionManager.Pin()->GetSelectedFlashPawn().Get();
                        Pawn->MoveBackward();
                        Pawn->PostEditMove(true);
                    }
                    return FReply::Handled();
                },
                [this]()
                {
                    return !bAutoCaptureInProgress
                        && !bDatasetCaptureInProgress
                        && SelectionManager.IsValid()
                        && SelectionManager.Pin()->GetSelectedFlashPawn().IsValid()
                        && SelectionManager.Pin()->GetSelectedFlashPawn()->GetPoseCount() > 0;
                },
                TEXT("Move FlashPawn to previous pose on path"),
                FMargin(8.f, 4.f))
        ]
        + SHorizontalBox::Slot().FillWidth(1.f).Padding(FMargin(4.f, 0.f, 0.f, 0.f))
        [
            FVCCSimUIHelpers::CreateActionButton(
                TEXT("Next Pose ▶"),
                FVCCSimUIHelpers::GetSecondaryButtonStyle(),
                [this]() -> FReply
                {
                    if (SelectionManager.IsValid() && SelectionManager.Pin()->GetSelectedFlashPawn().IsValid())
                    {
                        AFlashPawn* Pawn = SelectionManager.Pin()->GetSelectedFlashPawn().Get();
                        Pawn->MoveForward();
                        Pawn->PostEditMove(true);
                    }
                    return FReply::Handled();
                },
                [this]()
                {
                    return !bAutoCaptureInProgress
                        && !bDatasetCaptureInProgress
                        && SelectionManager.IsValid()
                        && SelectionManager.Pin()->GetSelectedFlashPawn().IsValid()
                        && SelectionManager.Pin()->GetSelectedFlashPawn()->GetPoseCount() > 0;
                },
                TEXT("Move FlashPawn to next pose on path"),
                FMargin(8.f, 4.f))
        ];
}

TSharedRef<SWidget> FVCCSimPanelPathImageCapture::CreateCaptureButtons()
{
    auto CanCaptureSingle = [this]() -> bool
    {
        if (bAutoCaptureInProgress || bDatasetCaptureInProgress || !SelectionManager.IsValid()) return false;
        TSharedPtr<FVCCSimPanelSelection> SM = SelectionManager.Pin();
        return SM.IsValid() && SM->GetSelectedFlashPawn().IsValid() && SM->HasAnyActiveCamera();
    };

    auto CanCaptureAll = [this]() -> bool
    {
        if (bDatasetCaptureInProgress) return false;
        if (bAutoCaptureInProgress) return true;  // allow stopping standalone auto-capture
        if (!SelectionManager.IsValid()) return false;
        TSharedPtr<FVCCSimPanelSelection> SM = SelectionManager.Pin();
        return SM.IsValid()
            && SM->GetSelectedFlashPawn().IsValid()
            && SM->GetSelectedFlashPawn()->GetPoseCount() > 0
            && SM->HasAnyActiveCamera();
    };

    return SNew(SHorizontalBox)
        + SHorizontalBox::Slot().FillWidth(1.f).Padding(FMargin(0.f, 0.f, 4.f, 0.f))
        [
            FVCCSimUIHelpers::CreateActionButton(
                TEXT("Capture Pose"),
                FVCCSimUIHelpers::GetSuccessButtonStyle(),
                [this]() { return OnCaptureImagesClicked(); },
                CanCaptureSingle,
                TEXT("Capture all active camera channels at the FlashPawn's current pose"))
        ]
        + SHorizontalBox::Slot().FillWidth(1.f).Padding(FMargin(4.f, 0.f, 0.f, 0.f))
        [
            FVCCSimUIHelpers::CreateDynamicButton(
                [this]() { return FText::FromString((bAutoCaptureInProgress && !bDatasetCaptureInProgress) ? TEXT("Stop Capture") : TEXT("Capture All")); },
                FVCCSimUIHelpers::GetPrimaryButtonStyle(),
                [this]() -> FReply
                {
                    if (bAutoCaptureInProgress)
                    {
                        StopAutoCapture();
                    }
                    else
                    {
                        StartAutoCapture();
                    }
                    return FReply::Handled();
                },
                CanCaptureAll,
                TEXT("Auto-step through every pose on the FlashPawn path and capture active channels"),
                FMargin(10.f, 5.f),
                &AutoCaptureButton)
        ];
}

// ============================================================================
// LIGHTING SCHEDULE & SUN POSITION CALCULATOR
// ============================================================================

TSharedRef<SWidget> FVCCSimPanelPathImageCapture::CreateLightingScheduleSection()
{
    TSharedRef<SVerticalBox> Entries = SNew(SVerticalBox);

    // Table header
    Entries->AddSlot().AutoHeight().Padding(FMargin(0.f, 0.f, 0.f, 4.f))
    [
        SNew(SHorizontalBox)
        + SHorizontalBox::Slot().AutoWidth().Padding(FMargin(0.f, 0.f, 4.f, 0.f))
        [
            SNew(STextBlock).Text(FText::FromString(TEXT("#"))).MinDesiredWidth(16.f)
                .Font(FVCCSimUIHelpers::FontMicroLabel()).ColorAndOpacity(FVCCSimUIHelpers::ColorTextMuted())
        ]
        + SHorizontalBox::Slot().FillWidth(1.f).Padding(FMargin(0.f, 0.f, 4.f, 0.f))
        [
            SNew(STextBlock).Text(FText::FromString(TEXT("Elev (°)")))
                .Font(FVCCSimUIHelpers::FontMicroLabel()).ColorAndOpacity(FVCCSimUIHelpers::ColorTextSecondary())
        ]
        + SHorizontalBox::Slot().FillWidth(1.f).Padding(FMargin(0.f, 0.f, 6.f, 0.f))
        [
            SNew(STextBlock).Text(FText::FromString(TEXT("Azim (°)")))
                .Font(FVCCSimUIHelpers::FontMicroLabel()).ColorAndOpacity(FVCCSimUIHelpers::ColorTextSecondary())
        ]
        + SHorizontalBox::Slot().AutoWidth().Padding(FMargin(0.f, 0.f, 6.f, 0.f))
        [
            SNew(STextBlock).Text(FText::FromString(TEXT("Apply"))).MinDesiredWidth(46.f).Justification(ETextJustify::Center)
                .Font(FVCCSimUIHelpers::FontMicroLabel()).ColorAndOpacity(FVCCSimUIHelpers::ColorTextMuted())
        ]
        + SHorizontalBox::Slot().AutoWidth()
        [
            SNew(STextBlock).Text(FText::FromString(TEXT("On")))
                .Font(FVCCSimUIHelpers::FontMicroLabel()).ColorAndOpacity(FVCCSimUIHelpers::ColorTextMuted())
        ]
    ];

    for (int32 i = 0; i < NumLightingConditions; ++i)
    {
        Entries->AddSlot().AutoHeight().Padding(FMargin(0.f, 2.f))
        [
            CreateLightingEntry(i)
        ];
    }

    return FVCCSimUIHelpers::CreateCollapsibleCard(
        TEXT("Lighting Schedule & Sun Calc"),
        SNew(SVerticalBox)
        + SVerticalBox::Slot().AutoHeight().Padding(FMargin(0.f, 0.f, 0.f, 8.f))
        [
            FVCCSimUIHelpers::CreateWell(Entries, FMargin(8.f, 6.f))
        ]
        + SVerticalBox::Slot().AutoHeight()
        [
            CreateSunPositionCalculatorWidget()
        ],
        bLightingScheduleExpanded,
        FVCCSimUIHelpers::CreateStatusBadge(
            [this]()
            {
                int32 Selected = 0;
                for (int32 i = 0; i < NumLightingConditions; ++i)
                    if (bLightingSelected[i]) ++Selected;
                return FText::FromString(FString::Printf(TEXT("%d / %d batch"), Selected, NumLightingConditions));
            },
            [this]()
            {
                for (int32 i = 0; i < NumLightingConditions; ++i)
                    if (bLightingSelected[i]) return FVCCSimUIHelpers::ColorAmber();
                return FVCCSimUIHelpers::ColorTextMuted();
            }));
}

TSharedRef<SWidget> FVCCSimPanelPathImageCapture::CreateLightingEntry(int32 Index)
{
    return SNew(SHorizontalBox)
        + SHorizontalBox::Slot().AutoWidth().VAlign(VAlign_Center).Padding(FMargin(0.f, 0.f, 4.f, 0.f))
        [
            SNew(STextBlock)
            .Text(FText::FromString(FString::Printf(TEXT("%d"), Index + 1)))
            .Font(FVCCSimUIHelpers::FontMono())
            .ColorAndOpacity(FVCCSimUIHelpers::ColorTextMuted())
            .MinDesiredWidth(16.f)
        ]
        + SHorizontalBox::Slot().FillWidth(1.f).VAlign(VAlign_Center).Padding(FMargin(0.f, 0.f, 4.f, 0.f))
        [
            SNew(SNumericEntryBox<float>)
            .Font(FVCCSimUIHelpers::FontLabel())
            .MinDesiredValueWidth(36.f)
            .Value_Lambda([this, Index]() { return TOptional<float>(LightingElevation[Index]); })
            .MinValue(0.f).MaxValue(90.f).Delta(1.f).AllowSpin(false)
            .ToolTipText(FText::FromString(TEXT("Sun elevation (°)")))
            .OnValueChanged_Lambda([this, Index](float Val)
            {
                LightingElevation[Index] = FMath::Clamp(Val, 0.f, 90.f);
            })
            .OnValueCommitted_Lambda([this, Index](float Val, ETextCommit::Type)
            {
                LightingElevation[Index] = FMath::Clamp(Val, 0.f, 90.f);
                SaveToConfigManager();
            })
        ]
        + SHorizontalBox::Slot().FillWidth(1.f).VAlign(VAlign_Center).Padding(FMargin(0.f, 0.f, 6.f, 0.f))
        [
            SNew(SNumericEntryBox<float>)
            .Font(FVCCSimUIHelpers::FontLabel())
            .MinDesiredValueWidth(36.f)
            .Value_Lambda([this, Index]() { return TOptional<float>(LightingAzimuth[Index]); })
            .MinValue(0.f).MaxValue(360.f).Delta(5.f).AllowSpin(false)
            .ToolTipText(FText::FromString(TEXT("Sun azimuth (°)")))
            .OnValueChanged_Lambda([this, Index](float Val)
            {
                LightingAzimuth[Index] = FMath::Clamp(Val, 0.f, 360.f);
            })
            .OnValueCommitted_Lambda([this, Index](float Val, ETextCommit::Type)
            {
                LightingAzimuth[Index] = FMath::Clamp(Val, 0.f, 360.f);
                SaveToConfigManager();
            })
        ]
        + SHorizontalBox::Slot().AutoWidth().VAlign(VAlign_Center).Padding(FMargin(0.f, 0.f, 6.f, 0.f))
        [
            FVCCSimUIHelpers::CreateActionButton(
                TEXT("Apply"),
                FVCCSimUIHelpers::GetSecondaryButtonStyle(),
                [this, Index]() { return OnApplyLightingClicked(Index); },
                nullptr,
                TEXT("Apply this sun elevation & azimuth to the scene"),
                FMargin(8.f, 3.f))
        ]
        + SHorizontalBox::Slot().AutoWidth().VAlign(VAlign_Center)
        [
            SNew(SCheckBox)
            .IsChecked_Lambda([this, Index]()
            {
                return bLightingSelected[Index] ? ECheckBoxState::Checked : ECheckBoxState::Unchecked;
            })
            .OnCheckStateChanged_Lambda([this, Index](ECheckBoxState State)
            {
                bLightingSelected[Index] = (State == ECheckBoxState::Checked);
                SaveToConfigManager();
            })
            .ToolTipText(FText::FromString(TEXT("Include this lighting slot in batch Capture Dataset")))
        ];
}

TSharedRef<SWidget> FVCCSimPanelPathImageCapture::CreateSunPositionCalculatorWidget()
{
    return FVCCSimUIHelpers::CreateWell(
        SNew(SVerticalBox)

        + SVerticalBox::Slot().AutoHeight().Padding(FMargin(0.f, 0.f, 0.f, 6.f))
        [
            SNew(STextBlock)
            .Text(FText::FromString(TEXT("SUN POSITION CALCULATOR")))
            .Font(FVCCSimUIHelpers::FontSubHeader())
            .ColorAndOpacity(FVCCSimUIHelpers::ColorAmber())
        ]

        // Lat / Lon / TZ
        + SVerticalBox::Slot().AutoHeight().Padding(FMargin(0.f, 0.f, 0.f, 6.f))
        [
            SNew(SHorizontalBox)
            + SHorizontalBox::Slot().FillWidth(1.f).Padding(FMargin(0.f, 0.f, 4.f, 0.f))
            [
                FVCCSimUIHelpers::CreateNumericFieldFloat(
                    TEXT("Lat"), SunCalcLatitude, -90.f, 90.f, 0.1f, false, FString(),
                    [this](float) { SaveToConfigManager(); })
            ]
            + SHorizontalBox::Slot().FillWidth(1.f).Padding(FMargin(2.f, 0.f))
            [
                FVCCSimUIHelpers::CreateNumericFieldFloat(
                    TEXT("Lon"), SunCalcLongitude, -180.f, 180.f, 0.1f, false, FString(),
                    [this](float) { SaveToConfigManager(); })
            ]
            + SHorizontalBox::Slot().FillWidth(0.75f).Padding(FMargin(4.f, 0.f, 0.f, 0.f))
            [
                FVCCSimUIHelpers::CreateNumericFieldFloat(
                    TEXT("UTC±"), SunCalcTimeZone, -12.f, 14.f, 0.5f, false, FString(),
                    [this](float) { SaveToConfigManager(); })
            ]
        ]

        // Year / Month / Day
        + SVerticalBox::Slot().AutoHeight().Padding(FMargin(0.f, 0.f, 0.f, 6.f))
        [
            SNew(SHorizontalBox)
            + SHorizontalBox::Slot().FillWidth(1.2f).Padding(FMargin(0.f, 0.f, 4.f, 0.f))
            [
                FVCCSimUIHelpers::CreateNumericFieldInt(
                    TEXT("Year"), SunCalcYear, 1900, 2100, 1, false, FString(),
                    [this](int32) { SaveToConfigManager(); })
            ]
            + SHorizontalBox::Slot().FillWidth(0.9f).Padding(FMargin(2.f, 0.f))
            [
                FVCCSimUIHelpers::CreateNumericFieldInt(
                    TEXT("Month"), SunCalcMonth, 1, 12, 1, false, FString(),
                    [this](int32) { SaveToConfigManager(); })
            ]
            + SHorizontalBox::Slot().FillWidth(0.9f).Padding(FMargin(4.f, 0.f, 0.f, 0.f))
            [
                FVCCSimUIHelpers::CreateNumericFieldInt(
                    TEXT("Day"), SunCalcDay, 1, 31, 1, false, FString(),
                    [this](int32) { SaveToConfigManager(); })
            ]
        ]

        // Hour / Minute / Target Slot
        + SVerticalBox::Slot().AutoHeight().Padding(FMargin(0.f, 0.f, 0.f, 8.f))
        [
            SNew(SHorizontalBox)
            + SHorizontalBox::Slot().FillWidth(1.f).Padding(FMargin(0.f, 0.f, 4.f, 0.f))
            [
                FVCCSimUIHelpers::CreateNumericFieldInt(
                    TEXT("Hour"), SunCalcHour, 0, 23, 1, false, FString(),
                    [this](int32) { SaveToConfigManager(); })
            ]
            + SHorizontalBox::Slot().FillWidth(1.f).Padding(FMargin(2.f, 0.f))
            [
                FVCCSimUIHelpers::CreateNumericFieldInt(
                    TEXT("Min"), SunCalcMinute, 0, 59, 5, false, FString(),
                    [this](int32) { SaveToConfigManager(); })
            ]
            + SHorizontalBox::Slot().FillWidth(0.9f).Padding(FMargin(4.f, 0.f, 0.f, 0.f))
            [
                FVCCSimUIHelpers::CreateNumericFieldInt(
                    TEXT("Slot #"), SunCalcFillSlot,
                    1, NumLightingConditions, 1, false, TEXT("Target lighting slot (1–5)"),
                    [this](int32) { SaveToConfigManager(); })
            ]
        ]

        // Actions
        + SVerticalBox::Slot().AutoHeight()
        [
            SNew(SHorizontalBox)
            + SHorizontalBox::Slot().FillWidth(1.f).Padding(FMargin(0.f, 0.f, 4.f, 0.f))
            [
                FVCCSimUIHelpers::CreateActionButton(
                    TEXT("Fill Slot"),
                    FVCCSimUIHelpers::GetSecondaryButtonStyle(),
                    [this]() { return OnFillFromSunPositionClicked(); },
                    nullptr,
                    TEXT("Write computed Elevation/Azimuth into the target slot"),
                    FMargin(8.f, 4.f))
            ]
            + SHorizontalBox::Slot().FillWidth(1.2f).Padding(FMargin(4.f, 0.f, 0.f, 0.f))
            [
                FVCCSimUIHelpers::CreateActionButton(
                    TEXT("Calculate & Apply"),
                    FVCCSimUIHelpers::GetPrimaryButtonStyle(),
                    [this]() { return OnCalculateSunPositionClicked(); },
                    nullptr,
                    TEXT("Compute sun elevation/azimuth and apply immediately to Directional Light"),
                    FMargin(8.f, 4.f))
            ]
        ],
        FMargin(8.f, 7.f));
}

// ============================================================================
// DATASET OUTPUT & CAPTURE
// ============================================================================

TSharedRef<SWidget> FVCCSimPanelPathImageCapture::CreateDatasetConfigSection()
{
    return SNew(SVerticalBox)
        + SVerticalBox::Slot().AutoHeight().Padding(FMargin(0.f, 0.f, 0.f, 6.f))
        [
            FVCCSimUIHelpers::CreateLabeledField(
                TEXT("Output Directory"),
                SNew(SHorizontalBox)
                + SHorizontalBox::Slot().FillWidth(1.f).Padding(FMargin(0.f, 0.f, 4.f, 0.f))
                [
                    SAssignNew(OutputDirTextBox, SEditableTextBox)
                    .Font(FVCCSimUIHelpers::FontMono())
                    .Text(FText::FromString(OutputDirectory))
                    .OnTextCommitted_Lambda([this](const FText& Text, ETextCommit::Type)
                    {
                        OutputDirectory = Text.ToString();
                        SaveToConfigManager();
                    })
                ]
                + SHorizontalBox::Slot().AutoWidth()
                [
                    FVCCSimUIHelpers::CreateActionButton(
                        TEXT("..."),
                        FVCCSimUIHelpers::GetSecondaryButtonStyle(),
                        [this]() { return OnBrowseOutputDirClicked(); },
                        nullptr,
                        TEXT("Browse output directory"),
                        FMargin(8.f, 3.f))
                ])
        ]
        + SVerticalBox::Slot().AutoHeight()
        [
            FVCCSimUIHelpers::CreateLabeledField(
                TEXT("Scene Name"),
                SAssignNew(SceneNameTextBox, SEditableTextBox)
                .Font(FVCCSimUIHelpers::FontLabel())
                .Text(FText::FromString(SceneName))
                .OnTextCommitted_Lambda([this](const FText& Text, ETextCommit::Type)
                {
                    SceneName = Text.ToString();
                    SaveToConfigManager();
                }))
        ];
}

TSharedRef<SWidget> FVCCSimPanelPathImageCapture::CreateDatasetCaptureSection()
{
    return SNew(SVerticalBox)

        // Output toggle chips
        + SVerticalBox::Slot()
        .AutoHeight()
        .Padding(FMargin(0.f, 0.f, 0.f, 8.f))
        [
            SNew(SWrapBox)
            .UseAllottedSize(true)
            .InnerSlotPadding(FVector2D(5.f, 5.f))

            + SWrapBox::Slot()
            [
                FVCCSimUIHelpers::CreateToggleChip(
                    TEXT("Photos"),
                    TEXT("Capture active camera channels for every FlashPawn pose. Off = export GT mesh only."),
                    [this]() { return bOutputImages; },
                    [this]() { bOutputImages = !bOutputImages; SaveToConfigManager(); },
                    [this]() { return !bDatasetCaptureInProgress; },
                    nullptr, /*bUseSuccessAccent=*/true)
            ]
            + SWrapBox::Slot()
            [
                FVCCSimUIHelpers::CreateToggleChip(
                    TEXT("Mesh"),
                    TEXT("Export GT mesh (gt_materials) for enabled target actors after capturing."),
                    [this]() { return bOutputMesh; },
                    [this]() { bOutputMesh = !bOutputMesh; SaveToConfigManager(); },
                    [this]() { return !bDatasetCaptureInProgress; },
                    nullptr, /*bUseSuccessAccent=*/true)
            ]
            + SWrapBox::Slot()
            [
                FVCCSimUIHelpers::CreateToggleChip(
                    TEXT("Reuse GT"),
                    TEXT("Reuse lighting-independent GT channels (BaseColor / MatProps / Normal / gt_materials) across lighting windows."),
                    [this]() { return bUseCaptureReuse; },
                    [this]() { bUseCaptureReuse = !bUseCaptureReuse; SaveToConfigManager(); },
                    [this]() { return !bDatasetCaptureInProgress; })
            ]
        ]

        // Hero Capture + Resume buttons
        + SVerticalBox::Slot()
        .AutoHeight()
        .Padding(FMargin(0.f, 0.f, 0.f, 5.f))
        [
            SNew(SHorizontalBox)
            + SHorizontalBox::Slot().FillWidth(1.6f).Padding(FMargin(0.f, 0.f, 4.f, 0.f))
            [
                FVCCSimUIHelpers::CreateDynamicButton(
                    [this]()
                    {
                        return FText::FromString(bDatasetCaptureInProgress
                            ? TEXT("Stop Capture")
                            : TEXT("Capture Dataset"));
                    },
                    bDatasetCaptureInProgress
                        ? FVCCSimUIHelpers::GetDangerButtonStyle()
                        : FVCCSimUIHelpers::GetSuccessButtonStyle(),
                    [this]() { return OnCaptureDatasetClicked(); },
                    [this]()
                    {
                        return bDatasetCaptureInProgress
                            || (!bAutoCaptureInProgress && !OutputDirectory.IsEmpty() && (bOutputImages || bOutputMesh));
                    },
                    TEXT("Run dataset capture into <Output>/<Scene>/captures/capture_<timestamp>. "
                         "Batch-captures all checked lighting slots if any are enabled."),
                    FMargin(10.f, 6.f),
                    &CaptureDatasetButton)
            ]
            + SHorizontalBox::Slot().FillWidth(0.8f).Padding(FMargin(4.f, 0.f, 0.f, 0.f))
            [
                FVCCSimUIHelpers::CreateActionButton(
                    TEXT("Resume"),
                    FVCCSimUIHelpers::GetPrimaryButtonStyle(),
                    [this]() { return OnResumeCaptureClicked(); },
                    [this]() { return HasResumableCapture(); },
                    TEXT("Continue the last interrupted dataset capture from capture_session.json"),
                    FMargin(8.f, 6.f))
            ]
        ]

        // Textured Mesh Export
        + SVerticalBox::Slot()
        .AutoHeight()
        [
            FVCCSimUIHelpers::CreateActionButton(
                TEXT("Export Textured Mesh (glTF)"),
                FVCCSimUIHelpers::GetSecondaryButtonStyle(),
                [this]() { return OnExportTexturedMeshClicked(); },
                [this]() { return !bDatasetCaptureInProgress && !OutputDirectory.IsEmpty(); },
                TEXT("Export enabled target actors as one glTF scene with baked material textures into <Output>/<Scene>/textured_mesh/scene.gltf"),
                FMargin(10.f, 5.f))
        ];
}
